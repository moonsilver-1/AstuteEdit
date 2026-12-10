"""Isolated-Subprocess Peak RSS, Exported Storage Size, and ONNX Runtime Benchmark.

Runs each model in a fresh isolated Python subprocess with 1-thread execution so
Peak RSS (VmHWM / ru_maxrss) and static working-set delta are never polluted by
prior models in the same process. Also benchmarks AstuteEdit-Mamba exported to
ONNX Runtime (pure ORT subprocess without `import torch`, FP32 + optional INT8)
and optional Jetson CUDA FP16.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

if os.name == "nt":
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from edge_deploy.edge_runtime import AttackWCETEdgeStep, NominalEdgeStep, load_checkpoint_compat
from edge_deploy.hw_telemetry import detect_hardware_profile
from src.models.models_v3 import build_model_v3


# ---------------------------------------------------------------------------
# ONNX-Compatible Consensus & Step Wrappers (replaces aten::median with sort)
# ---------------------------------------------------------------------------
def _onnx_trimmed_consensus(
    pred: torch.Tensor,
    logits: torch.Tensor,
    trim_beta: float = 0.30,
    gamma: float = 2.0,
) -> torch.Tensor:
    """Exact replica of trimmed_reweighted consensus when all K=7 donors are valid,
    using torch.sort instead of torch.median for full ONNX opset >= 13 compatibility.
    """
    k = pred.size(-2)
    trim = min(int(math.floor(trim_beta * k)), (k - 1) // 2)
    sorted_vals, _ = torch.sort(pred, dim=-2)
    center = sorted_vals[..., trim : k - trim, :].mean(dim=-2)
    weights = torch.softmax(logits.unsqueeze(-1) - gamma * (pred - center.unsqueeze(-2)).abs(), dim=-2)
    return (weights * pred).sum(dim=-2)


class _ONNXMemoryQuery(nn.Module):
    def __init__(self, mem: nn.Module) -> None:
        super().__init__()
        n_val = int(mem.bank_count[0].item())
        self.register_buffer("kb", mem.bank_keys[:n_val].detach().clone())
        self.register_buffer("vb", mem.bank_vals[:n_val].detach().clone())
        self.register_buffer("tb", mem.bank_times[:n_val].detach().clone())
        self.top_k = int(mem.top_k)
        self.trim_beta = float(mem.trim_beta)
        self.gamma_robust = float(mem.gamma_robust)
        self.query_proj = mem.query_proj
        self.val_proj = mem.val_proj
        self.donor_dec = mem.donor_dec
        self.arb_gate = mem.arb_gate

    def forward(
        self, h_state: torch.Tensor, x_int: torch.Tensor, phys_res: torch.Tensor, qt: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # h_state: (B, 1, D), x_int: (B, 1, C), phys_res: (B, 1, C), qt: (B, 1)
        q = F.normalize(self.query_proj(h_state), dim=-1)
        sim = torch.matmul(q, self.kb.transpose(0, 1)) * 10.0
        causal_ok = self.tb.view(1, 1, -1) <= (qt.unsqueeze(-1) - 1.0)
        sim = sim.masked_fill(~causal_ok, -1e4)
        top_sims, top_idx = torch.topk(sim, k=self.top_k, dim=-1)
        ret_vals = self.vb[top_idx]
        d_emb = self.val_proj(ret_vals)
        h_exp = h_state.unsqueeze(2).expand(-1, -1, self.top_k, -1)
        donor_preds = ret_vals + 0.25 * self.donor_dec(torch.cat([h_exp, d_emb], dim=-1))
        x_ret = _onnx_trimmed_consensus(donor_preds, top_sims, self.trim_beta, self.gamma_robust)
        # Estimate spread via trimmed IQR-like proxy without aten::median
        sorted_p, _ = torch.sort(donor_preds, dim=-2)
        med = sorted_p[..., (self.top_k - 1) // 2, :]
        sorted_d, _ = torch.sort((donor_preds - med.unsqueeze(-2)).abs(), dim=-2)
        donor_mad = sorted_d[..., (self.top_k - 1) // 2, :]
        disagree = (x_ret - x_int).abs()
        arb_w = torch.sigmoid(self.arb_gate(torch.stack([donor_mad, disagree, phys_res], dim=-1))).squeeze(-1)
        x_arb = arb_w * x_ret + (1.0 - arb_w) * x_int
        return x_ret, x_arb


class NominalEdgeStepONNX(nn.Module):
    def __init__(self, mod: nn.Module) -> None:
        super().__init__()
        nom = NominalEdgeStep(mod)
        self.joint_in = nom.joint_in
        self.peer_mlp = nom.peer_mlp
        self.phys_dec = nom.phys_dec
        self.joint_rec_head = nom.joint_rec_head
        self.temp_h1_head = nom.temp_h1_head
        self.ssm0 = nom.ssm0
        self.ssm1 = nom.ssm1
        self._ssm_step = nom._ssm_step
        self.mem_onnx = _ONNXMemoryQuery(nom.memory)
        for name in ("w_eff", "lin_bias", "a_phys_nom", "ce_1", "a_neg_0", "a_neg_1", "d_skip_0", "d_skip_1", "cw_0", "cb_0", "cw_1", "cb_1"):
            self.register_buffer(name, getattr(nom, name).detach().clone())

    def forward(
        self, x_t: torch.Tensor, prev_h: torch.Tensor, h0: torch.Tensor, cb0: torch.Tensor, h1: torch.Tensor, cb1: torch.Tensor, qt: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        x_lin = F.linear(x_t, self.w_eff, self.lin_bias)
        ce = self.ce_1.unsqueeze(0).expand(x_t.shape[0], -1, -1)
        phi = self.peer_mlp(torch.cat([x_t.unsqueeze(-1), ce], dim=-1))
        ctx = torch.matmul(self.a_phys_nom, phi)
        x_phys = x_lin + self.phys_dec(torch.cat([ctx, ce], dim=-1)).squeeze(-1)

        h = self.joint_in(x_t)
        h, nh0, ncb0 = self._ssm_step(self.ssm0, h, h0, cb0, self.a_neg_0, self.d_skip_0, self.cw_0, self.cb_0)
        h, nh1, ncb1 = self._ssm_step(self.ssm1, h, h1, cb1, self.a_neg_1, self.d_skip_1, self.cw_1, self.cb_1)
        x_joint_rec = self.joint_rec_head(h)
        x_temp = self.temp_h1_head(prev_h)
        x_int = 0.85 * x_phys + 0.15 * x_joint_rec
        phys_res = (x_t - x_phys).abs()
        _, x_arb = self.mem_onnx(h.unsqueeze(1), x_int.unsqueeze(1), phys_res.unsqueeze(1), qt)
        return x_arb.squeeze(1), x_phys, x_temp, h, nh0, ncb0, nh1, ncb1


class AttackWCETEdgeStepONNX(NominalEdgeStepONNX):
    def __init__(self, mod: nn.Module) -> None:
        super().__init__(mod)
        wc = AttackWCETEdgeStep(mod)
        self.register_buffer("logits_nom", wc.logits_nom.detach().clone())
        self.register_buffer("off_diag_mask", wc.off_diag_mask.detach().clone())

    def _masked_peer_phys(self, x_t: torch.Tensor, mask_atk: torch.Tensor) -> torch.Tensor:
        x_m = x_t * mask_atk
        x_lin = F.linear(x_m, self.w_eff, self.lin_bias)
        ce = self.ce_1.unsqueeze(0).expand(x_t.shape[0], -1, -1)
        phi = self.peer_mlp(torch.cat([x_m.unsqueeze(-1), ce], dim=-1))
        peer_bad = (mask_atk < 0.5).unsqueeze(1)
        valid_cnt = (mask_atk.unsqueeze(1) * self.off_diag_mask.unsqueeze(0)).sum(dim=-1, keepdim=True)
        safe_mask = (valid_cnt > 0.5) & peer_bad
        logits = self.logits_nom.unsqueeze(0).masked_fill(safe_mask, -1e9)
        a_phys = torch.softmax(logits, dim=-1)
        ctx = torch.matmul(a_phys, phi)
        return x_lin + self.phys_dec(torch.cat([ctx, ce], dim=-1)).squeeze(-1)

    def forward(
        self, x_t: torch.Tensor, mask_atk: torch.Tensor, prev_h: torch.Tensor, h0: torch.Tensor, cb0: torch.Tensor, h1: torch.Tensor, cb1: torch.Tensor, qt: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        x_lin1 = F.linear(x_t, self.w_eff, self.lin_bias)
        ce = self.ce_1.unsqueeze(0).expand(x_t.shape[0], -1, -1)
        phi1 = self.peer_mlp(torch.cat([x_t.unsqueeze(-1), ce], dim=-1))
        x_phys1 = x_lin1 + self.phys_dec(torch.cat([torch.matmul(self.a_phys_nom, phi1), ce], dim=-1)).squeeze(-1)

        h_tmp = self.joint_in(x_t)
        h_tmp, _, _ = self._ssm_step(self.ssm0, h_tmp, h0, cb0, self.a_neg_0, self.d_skip_0, self.cw_0, self.cb_0)
        h_tmp, _, _ = self._ssm_step(self.ssm1, h_tmp, h1, cb1, self.a_neg_1, self.d_skip_1, self.cw_1, self.cb_1)
        x_j1 = self.joint_rec_head(h_tmp)
        x_ret, _ = self.mem_onnx(
            h_tmp.unsqueeze(1), (0.85 * x_phys1 + 0.15 * x_j1).unsqueeze(1), (x_t - x_phys1).abs().unsqueeze(1), qt
        )
        x_phys2 = self._masked_peer_phys(x_t, mask_atk)
        x_rec = 0.5 * x_ret.squeeze(1) + 0.5 * x_phys2
        x_san = x_t * mask_atk + x_rec * (1.0 - mask_atk)
        x_in2 = x_san * mask_atk + x_phys2 * (1.0 - mask_atk)
        h_out = self.joint_in(x_in2)
        h_out, nh0, ncb0 = self._ssm_step(self.ssm0, h_out, h0, cb0, self.a_neg_0, self.d_skip_0, self.cw_0, self.cb_0)
        h_out, nh1, ncb1 = self._ssm_step(self.ssm1, h_out, h1, cb1, self.a_neg_1, self.d_skip_1, self.cw_1, self.cb_1)
        return x_san, h_out, nh0, ncb0, nh1, ncb1


# ---------------------------------------------------------------------------
# Subprocess Snippets
# ---------------------------------------------------------------------------
_TORCH_IDLE_RSS_CODE = r"""
import json, os, psutil, torch
torch.set_num_threads(1)
p = psutil.Process(os.getpid())
vm_hwm_mb = None
try:
    for ln in open('/proc/self/status'):
        if ln.startswith('VmHWM:'):
            vm_hwm_mb = int(ln.split()[1]) / 1024.0
except Exception:
    pass
print(json.dumps({"rss_mb": p.memory_info().rss / (1024**2), "vm_hwm_mb": vm_hwm_mb}))
"""

_SUB_TORCH_MODEL_CODE = r"""
import json, os, sys, tempfile, psutil, numpy as np, torch
from pathlib import Path
sys.path.insert(0, os.getcwd())
torch.set_num_threads(1)
mname = sys.argv[1]
n_ch = int(sys.argv[2])
L = int(sys.argv[3])
ckpt_dir = Path(sys.argv[4])

def _vmhwm():
    try:
        for ln in open('/proc/self/status'):
            if ln.startswith('VmHWM:'):
                return int(ln.split()[1]) / 1024.0
    except Exception:
        pass
    return None

proc = psutil.Process(os.getpid())
rss_before_mb = proc.memory_info().rss / (1024**2)

disk_kb = 0.0
state_kb = 0.0

if mname in ("AstuteEdit_Nom", "AstuteEdit_WCET", "AstuteEdit_Both"):
    nom_p = ckpt_dir / "astute_edit_hai23_nom_jit.pt"
    wc_p = ckpt_dir / "astute_edit_hai23_wcet_jit.pt"
    from edge_deploy.edge_runtime import load_checkpoint_compat, trace_edge_bundles
    from src.models.models_v3 import build_model_v3
    ckpt = load_checkpoint_compat(ckpt_dir / "astute_edit_hai23.pt", map_location="cpu")
    mod = build_model_v3("AstuteEditMamba_v3", n_channels=int(ckpt["n_channels"]), d_joint=int(ckpt.get("d_joint", 24)), n_layers=int(ckpt.get("n_layers", 2))).cpu().eval()
    mod.load_state_dict(ckpt["model_state_dict"])
    nom_jit, wc_jit = trace_edge_bundles(mod, n_channels=int(ckpt["n_channels"]), d_joint=int(ckpt.get("d_joint", 24)), device="cpu")
    with tempfile.TemporaryDirectory() as td:
        if mname in ("AstuteEdit_Nom", "AstuteEdit_Both"):
            p1 = Path(td) / "nom.pt"; torch.jit.save(nom_jit, str(p1)); disk_kb += p1.stat().st_size / 1024.0
        if mname in ("AstuteEdit_WCET", "AstuteEdit_Both"):
            p2 = Path(td) / "wcet.pt"; torch.jit.save(wc_jit, str(p2)); disk_kb += p2.stat().st_size / 1024.0
    state_kb = (sum(p.numel() * p.element_size() for p in mod.parameters()) + sum(b.numel() * b.element_size() for b in mod.buffers())) / 1024.0
    x_t = torch.randn(1, n_ch)
    mask = torch.ones(1, n_ch); mask[0, :4] = 0.0
    args_n = (x_t, torch.zeros(1, 24), torch.zeros(1, 48), torch.zeros(1, 48, 3), torch.zeros(1, 48), torch.zeros(1, 48, 3), torch.tensor([[1000.0]]))
    args_w = (x_t, mask, torch.zeros(1, 24), torch.zeros(1, 48), torch.zeros(1, 48, 3), torch.zeros(1, 48), torch.zeros(1, 48, 3), torch.tensor([[1000.0]]))
    with torch.inference_mode():
        for _ in range(60):
            if mname in ("AstuteEdit_Nom", "AstuteEdit_Both"): _ = nom_jit(*args_n)
            if mname in ("AstuteEdit_WCET", "AstuteEdit_Both"): _ = wc_jit(*args_w)
elif mname == "SubPCA":
    x = np.random.randn(512, n_ch).astype(np.float64)
    med = np.median(x, axis=0); mad = np.maximum(1.4826 * np.median(np.abs(x - med), axis=0), 1e-3)
    mu = x.mean(axis=0); _, _, vt = np.linalg.svd(x - mu, full_matrices=False)
    basis = vt[:max(1, n_ch // 2)].T.copy()
    state_kb = (med.nbytes + mad.nbytes + mu.nbytes + basis.nbytes) / 1024.0
    disk_kb = state_kb
    xt = np.random.randn(n_ch).astype(np.float64)
    for _ in range(100):
        _ = np.abs((xt - mu) - ((xt - mu) @ basis) @ basis.T)
elif mname == "NaiveOnlineTTA":
    from src.baselines import build_baseline
    bm = build_baseline("NaiveOnlineTTA", n_channels=n_ch, window_size=L, device="cpu")
    net = bm.get_torch_module().cpu().eval()
    opt = torch.optim.Adam(net.parameters(), lr=5e-4)
    state_kb = (sum(p.numel() * p.element_size() for p in net.parameters()) + sum(b.numel() * b.element_size() for b in net.buffers())) / 1024.0
    xb = torch.randn(1, L, n_ch); yb = xb[:, -1, :].clone()
    with tempfile.TemporaryDirectory() as td:
        p1 = Path(td) / "tta.pt"; torch.save(net.state_dict(), str(p1)); disk_kb = p1.stat().st_size / 1024.0
    for _ in range(15):
        net.train(); pr = net(xb); loss = torch.nn.functional.smooth_l1_loss(pr, yb)
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
else:
    from src.baselines import build_baseline
    bm = build_baseline(mname, n_channels=n_ch, window_size=L, device="cpu")
    if mname == "ModAAKR":
        bm.fit(np.random.randn(512, n_ch).astype(np.float32))
    mod = bm.get_torch_module().cpu().eval()
    state_kb = (sum(p.numel() * p.element_size() for p in mod.parameters()) + sum(b.numel() * b.element_size() for b in mod.buffers())) / 1024.0
    xb = torch.randn(1, L, n_ch)
    with torch.inference_mode():
        try:
            tr = torch.jit.freeze(torch.jit.trace(mod, (xb,), check_trace=False))
        except Exception:
            tr = mod
        with tempfile.TemporaryDirectory() as td:
            p1 = Path(td) / "b.pt"
            try:
                torch.jit.save(tr, str(p1))
            except Exception:
                torch.save(mod.state_dict(), str(p1))
            disk_kb = p1.stat().st_size / 1024.0
        for _ in range(40):
            _ = tr(xb)

rss_after_mb = proc.memory_info().rss / (1024**2)
hwm = _vmhwm()
print(json.dumps({
    "model": mname,
    "L": L,
    "disk_kb": round(disk_kb, 2),
    "state_kb": round(state_kb, 2),
    "rss_before_mb": round(rss_before_mb, 2),
    "peak_rss_mb": round(hwm if hwm is not None else rss_after_mb, 2),
    "rss_after_mb": round(rss_after_mb, 2),
    "rss_delta_mb": round(max(0.0, (hwm if hwm is not None else rss_after_mb) - rss_before_mb), 2),
}))
"""

_SUB_PURE_ORT_CODE = r"""
import json, os, sys, time, psutil, numpy as np
import onnxruntime as ort

onnx_path = sys.argv[1]
mode = sys.argv[2]  # nom or wcet
n_ch = int(sys.argv[3])
runs = int(sys.argv[4])

def _vmhwm():
    try:
        for ln in open('/proc/self/status'):
            if ln.startswith('VmHWM:'):
                return int(ln.split()[1]) / 1024.0
    except Exception:
        pass
    return None

proc = psutil.Process(os.getpid())
so = ort.SessionOptions()
so.intra_op_num_threads = 1
so.inter_op_num_threads = 1
sess = ort.InferenceSession(onnx_path, sess_options=so, providers=["CPUExecutionProvider"])

rng = np.random.default_rng(42)
inputs = {
    "x_t": rng.standard_normal((1, n_ch), dtype=np.float32),
    "prev_h": np.zeros((1, 24), dtype=np.float32),
    "h0": np.zeros((1, 48), dtype=np.float32),
    "cb0": np.zeros((1, 48, 3), dtype=np.float32),
    "h1": np.zeros((1, 48), dtype=np.float32),
    "cb1": np.zeros((1, 48, 3), dtype=np.float32),
    "qt": np.array([[1000.0]], dtype=np.float32),
}
if mode == "wcet":
    mask = np.ones((1, n_ch), dtype=np.float32)
    mask[0, :4] = 0.0
    inputs["mask_atk"] = mask

feed = {inp.name: inputs[inp.name] for inp in sess.get_inputs()}

for _ in range(30):
    _ = sess.run(None, feed)
lats = []
for _ in range(runs):
    t0 = time.perf_counter()
    _ = sess.run(None, feed)
    lats.append((time.perf_counter() - t0) * 1000.0)
arr = np.asarray(lats, dtype=np.float64)
hwm = _vmhwm()
rss = proc.memory_info().rss / (1024**2)
print(json.dumps({
    "onnx_file_kb": round(os.path.getsize(onnx_path) / 1024.0, 2),
    "ort_version": ort.__version__,
    "peak_rss_mb": round(hwm if hwm is not None else rss, 2),
    "rss_mb": round(rss, 2),
    "mean_ms": float(np.mean(arr)),
    "p99_ms": float(np.percentile(arr, 99)),
}))
"""


def _export_onnx_models(ckpt_path: Path, out_dir: Path) -> Dict[str, Any]:
    ckpt = load_checkpoint_compat(ckpt_path, map_location="cpu")
    n_ch = int(ckpt["n_channels"])
    d_j = int(ckpt.get("d_joint", 24))
    mod = build_model_v3(
        "AstuteEditMamba_v3",
        n_channels=n_ch,
        d_joint=d_j,
        n_layers=int(ckpt.get("n_layers", 2)),
        bank_size=int(ckpt.get("bank_size", 256)),
        top_k=int(ckpt.get("top_k", 7)),
        trim_beta=float(ckpt.get("trim_beta", 0.30)),
    ).cpu().eval()
    mod.load_state_dict(ckpt["model_state_dict"])

    nom_pt = NominalEdgeStep(mod).cpu().eval()
    wc_pt = AttackWCETEdgeStep(mod).cpu().eval()
    nom_ox = NominalEdgeStepONNX(mod).cpu().eval()
    wc_ox = AttackWCETEdgeStepONNX(mod).cpu().eval()

    x_t = torch.randn(1, n_ch)
    mask = torch.ones(1, n_ch)
    mask[0, :4] = 0.0
    prev_h = torch.zeros(1, d_j)
    h0 = torch.zeros(1, d_j * 2)
    cb0 = torch.zeros(1, d_j * 2, 3)
    h1 = torch.zeros(1, d_j * 2)
    cb1 = torch.zeros(1, d_j * 2, 3)
    qt = torch.tensor([[1000.0]], dtype=torch.float32)

    args_n = (x_t, prev_h, h0, cb0, h1, cb1, qt)
    args_w = (x_t, mask, prev_h, h0, cb0, h1, cb1, qt)

    out_dir.mkdir(parents=True, exist_ok=True)
    nom_onnx_p = out_dir / "astute_edit_hai23_nom.onnx"
    wc_onnx_p = out_dir / "astute_edit_hai23_wcet.onnx"

    torch.onnx.export(
        nom_ox,
        args_n,
        str(nom_onnx_p),
        opset_version=14,
        do_constant_folding=True,
        input_names=["x_t", "prev_h", "h0", "cb0", "h1", "cb1", "qt"],
    )
    torch.onnx.export(
        wc_ox,
        args_w,
        str(wc_onnx_p),
        opset_version=14,
        do_constant_folding=True,
        input_names=["x_t", "mask_atk", "prev_h", "h0", "cb0", "h1", "cb1", "qt"],
    )

    info: Dict[str, Any] = {
        "nom_fp32_path": str(nom_onnx_p),
        "wcet_fp32_path": str(wc_onnx_p),
        "nom_int8_path": None,
        "wcet_int8_path": None,
        "parity": {},
    }

    # Verify ONNX FP32 numerical equivalence vs PyTorch NominalEdgeStep / AttackWCETEdgeStep
    try:
        import onnxruntime as ort

        with torch.inference_mode():
            pt_n = nom_pt(*args_n)[0].numpy()
            pt_w = wc_pt(*args_w)[0].numpy()
        so = ort.SessionOptions()
        so.intra_op_num_threads = 1
        sn = ort.InferenceSession(str(nom_onnx_p), sess_options=so, providers=["CPUExecutionProvider"])
        sw = ort.InferenceSession(str(wc_onnx_p), sess_options=so, providers=["CPUExecutionProvider"])
        map_n = dict(zip(["x_t", "prev_h", "h0", "cb0", "h1", "cb1", "qt"], [a.numpy() for a in args_n]))
        map_w = dict(zip(["x_t", "mask_atk", "prev_h", "h0", "cb0", "h1", "cb1", "qt"], [a.numpy() for a in args_w]))
        feed_n = {i.name: map_n[i.name] for i in sn.get_inputs()}
        feed_w = {i.name: map_w[i.name] for i in sw.get_inputs()}
        ort_n = sn.run(None, feed_n)[0]
        ort_w = sw.run(None, feed_w)[0]
        info["parity"]["nom_onnx_fp32_max_diff"] = float(np.max(np.abs(pt_n - ort_n)))
        info["parity"]["wcet_onnx_fp32_max_diff"] = float(np.max(np.abs(pt_w - ort_w)))
    except Exception as exc:
        info["parity"]["fp32_error"] = str(exc)

    # Optional dynamic INT8 quantization if onnxruntime.quantization is available
    try:
        from onnxruntime.quantization import QuantType, quantize_dynamic

        nom_q = out_dir / "astute_edit_hai23_nom_int8.onnx"
        wc_q = out_dir / "astute_edit_hai23_wcet_int8.onnx"
        quantize_dynamic(str(nom_onnx_p), str(nom_q), weight_type=QuantType.QUInt8)
        quantize_dynamic(str(wc_onnx_p), str(wc_q), weight_type=QuantType.QUInt8)
        info["nom_int8_path"] = str(nom_q)
        info["wcet_int8_path"] = str(wc_q)
    except Exception as exc:
        info["int8_error"] = str(exc)

    return info


def main() -> None:
    parser = argparse.ArgumentParser(description="Isolated Peak RSS, Storage Size, and ONNX Runtime Benchmark.")
    parser.add_argument("--checkpoint-dir", type=str, default=str(REPO_ROOT / "checkpoints"))
    parser.add_argument("--L", type=int, default=512, help="Window horizon for windowed baseline memory profiling.")
    parser.add_argument("--runs", type=int, default=150)
    parser.add_argument("--output", type=str, default="auto")
    args = parser.parse_args()

    hw = detect_hardware_profile()
    ckpt_dir = Path(args.checkpoint_dir)
    env = dict(os.environ)
    env.update({"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"})

    print(f"Memory & ONNX Suite | Board: {hw['board_model']} [{hw['board_tag']}] | PyTorch={torch.__version__}")

    # 1. Bare Python+PyTorch RSS baseline
    bare_out = subprocess.check_output([sys.executable, "-c", _TORCH_IDLE_RSS_CODE], cwd=str(REPO_ROOT), env=env, text=True)
    bare_info = json.loads(bare_out.strip().splitlines()[-1])
    print(f"  [Bare torch import] RSS={bare_info['rss_mb']:.2f} MB (VmHWM={bare_info['vm_hwm_mb']} MB)")

    # 2. Isolated subprocess Peak RSS + Disk Size across all models (C=86)
    models = [
        "AstuteEdit_Nom",
        "AstuteEdit_WCET",
        "AstuteEdit_Both",
        "SubPCA",
        "ModAAKR",
        "GDN",
        "AnomalyTransformer",
        "SAITS",
        "TranAD",
        "ModernTCN",
        "NaiveOnlineTTA",
        "CLAF",
        "MambaDiff",
        "DyEdgeGAT",
        "CATCH",
    ]
    torch_mem: Dict[str, Any] = {}
    for m in models:
        try:
            out_s = subprocess.check_output(
                [sys.executable, "-c", _SUB_TORCH_MODEL_CODE, m, "86", str(args.L), str(ckpt_dir)],
                cwd=str(REPO_ROOT),
                env=env,
                text=True,
                stderr=subprocess.PIPE,
            )
            rec = json.loads(out_s.strip().splitlines()[-1])
            torch_mem[m] = rec
            print(
                f"  [Torch RSS L={args.L}] {m:20s}: disk={rec['disk_kb']:7.1f} KB | "
                f"state={rec['state_kb']:6.1f} KB | PeakRSS={rec['peak_rss_mb']:6.2f} MB (+{rec['rss_delta_mb']:5.2f} MB)"
            )
        except subprocess.CalledProcessError as exc:
            torch_mem[m] = {"error": exc.stderr[-400:] if exc.stderr else str(exc)}
            print(f"  [Torch RSS] {m:20s}: ERROR {torch_mem[m]['error']}")

    # 3. Export (or reuse pre-exported) ONNX models & run pure ONNX Runtime subprocess (no torch imported!)
    onnx_results: Dict[str, Any] = {"available": False}
    pre_nom = ckpt_dir / "astute_edit_hai23_nom.onnx"
    pre_wc = ckpt_dir / "astute_edit_hai23_wcet.onnx"
    pre_nom_q = ckpt_dir / "astute_edit_hai23_nom_int8.onnx"
    pre_wc_q = ckpt_dir / "astute_edit_hai23_wcet_int8.onnx"
    with tempfile.TemporaryDirectory() as td:
        try:
            if pre_nom.exists() and pre_wc.exists():
                exp_info: Dict[str, Any] = {
                    "nom_fp32_path": str(pre_nom),
                    "wcet_fp32_path": str(pre_wc),
                    "nom_int8_path": str(pre_nom_q) if pre_nom_q.exists() else None,
                    "wcet_int8_path": str(pre_wc_q) if pre_wc_q.exists() else None,
                    "parity": {},
                }
                try:
                    import onnxruntime as ort
                    ckpt = load_checkpoint_compat(ckpt_dir / "astute_edit_hai23.pt", map_location="cpu")
                    mod = build_model_v3("AstuteEditMamba_v3", n_channels=86, d_joint=24, n_layers=2).cpu().eval()
                    mod.load_state_dict(ckpt["model_state_dict"])
                    nom_pt = NominalEdgeStep(mod).cpu().eval()
                    wc_pt = AttackWCETEdgeStep(mod).cpu().eval()
                    x_t = torch.randn(1, 86); mask = torch.ones(1, 86); mask[0, :4] = 0.0
                    an = (x_t, torch.zeros(1, 24), torch.zeros(1, 48), torch.zeros(1, 48, 3), torch.zeros(1, 48), torch.zeros(1, 48, 3), torch.tensor([[1000.0]]))
                    aw = (x_t, mask, torch.zeros(1, 24), torch.zeros(1, 48), torch.zeros(1, 48, 3), torch.zeros(1, 48), torch.zeros(1, 48, 3), torch.tensor([[1000.0]]))
                    with torch.inference_mode():
                        pt_n = nom_pt(*an)[0].numpy(); pt_w = wc_pt(*aw)[0].numpy()
                    so = ort.SessionOptions(); so.intra_op_num_threads = 1
                    sn = ort.InferenceSession(str(pre_nom), sess_options=so, providers=["CPUExecutionProvider"])
                    sw = ort.InferenceSession(str(pre_wc), sess_options=so, providers=["CPUExecutionProvider"])
                    mn = dict(zip(["x_t", "prev_h", "h0", "cb0", "h1", "cb1", "qt"], [a.numpy() for a in an]))
                    mw = dict(zip(["x_t", "mask_atk", "prev_h", "h0", "cb0", "h1", "cb1", "qt"], [a.numpy() for a in aw]))
                    on = sn.run(None, {i.name: mn[i.name] for i in sn.get_inputs()})[0]
                    ow = sw.run(None, {i.name: mw[i.name] for i in sw.get_inputs()})[0]
                    exp_info["parity"]["nom_onnx_fp32_max_diff"] = float(np.max(np.abs(pt_n - on)))
                    exp_info["parity"]["wcet_onnx_fp32_max_diff"] = float(np.max(np.abs(pt_w - ow)))
                except Exception as exc_p:
                    exp_info["parity"]["error"] = str(exc_p)
            else:
                exp_info = _export_onnx_models(ckpt_dir / "astute_edit_hai23.pt", Path(td))
            onnx_results = {"available": True, "parity": exp_info["parity"], "fp32": {}, "int8": {}}
            for mode_tag, key in (("nom", "nom_fp32_path"), ("wcet", "wcet_fp32_path")):
                out_s = subprocess.check_output(
                    [sys.executable, "-c", _SUB_PURE_ORT_CODE, exp_info[key], mode_tag, "86", str(args.runs)],
                    cwd=str(REPO_ROOT),
                    env=env,
                    text=True,
                )
                r = json.loads(out_s.strip().splitlines()[-1])
                onnx_results["fp32"][mode_tag] = r
                print(
                    f"  [Pure ORT FP32 {mode_tag:4s}] file={r['onnx_file_kb']:.1f} KB | "
                    f"PeakRSS={r['peak_rss_mb']:.2f} MB | lat={r['mean_ms']:.3f}ms (P99={r['p99_ms']:.3f}ms)"
                )
            if exp_info.get("nom_int8_path") and exp_info.get("wcet_int8_path"):
                for mode_tag, key in (("nom", "nom_int8_path"), ("wcet", "wcet_int8_path")):
                    try:
                        out_s = subprocess.check_output(
                            [sys.executable, "-c", _SUB_PURE_ORT_CODE, exp_info[key], mode_tag, "86", str(args.runs)],
                            cwd=str(REPO_ROOT),
                            env=env,
                            text=True,
                            stderr=subprocess.PIPE,
                        )
                        r = json.loads(out_s.strip().splitlines()[-1])
                        onnx_results["int8"][mode_tag] = r
                        print(
                            f"  [Pure ORT INT8 {mode_tag:4s}] file={r['onnx_file_kb']:.1f} KB | "
                            f"PeakRSS={r['peak_rss_mb']:.2f} MB | lat={r['mean_ms']:.3f}ms (P99={r['p99_ms']:.3f}ms)"
                        )
                    except Exception as exc_q:
                        onnx_results["int8"][mode_tag] = {"error": str(exc_q)}
            else:
                onnx_results["int8_note"] = exp_info.get("int8_error", "not_generated")
        except Exception as exc:
            onnx_results = {"available": False, "error": str(exc)}
            print(f"  [ONNX] Export/bench failed: {exc}")

    # 4. Optional Jetson CUDA FP16 benchmark
    cuda_fp16: Dict[str, Any] = {"available": False}
    if hw["board_tag"].startswith("jetson") and torch.cuda.is_available():
        try:
            ckpt = load_checkpoint_compat(ckpt_dir / "astute_edit_hai23.pt", map_location="cpu")
            mod = build_model_v3("AstuteEditMamba_v3", n_channels=86, d_joint=24, n_layers=2).cpu().eval()
            mod.load_state_dict(ckpt["model_state_dict"])
            nom_fp32 = NominalEdgeStep(mod).cuda().eval()
            nom_fp16 = NominalEdgeStep(mod).cuda().half().eval()
            x_t = torch.randn(1, 86, device="cuda")
            args32 = (x_t, torch.zeros(1, 24, device="cuda"), torch.zeros(1, 48, device="cuda"), torch.zeros(1, 48, 3, device="cuda"), torch.zeros(1, 48, device="cuda"), torch.zeros(1, 48, 3, device="cuda"), torch.tensor([[1000.0]], device="cuda"))
            args16 = (x_t.half(), args32[1].half(), args32[2].half(), args32[3].half(), args32[4].half(), args32[5].half(), args32[6].half())
            with torch.inference_mode():
                o32 = nom_fp32(*args32)[0].float()
                o16 = nom_fp16(*args16)[0].float()
                diff16 = float((o32 - o16).abs().max().item())
                for _ in range(30):
                    _ = nom_fp16(*args16)
                torch.cuda.synchronize()
                lats = []
                for _ in range(args.runs):
                    t0 = os.times()
                    import time
                    ts = time.perf_counter()
                    _ = nom_fp16(*args16)
                    torch.cuda.synchronize()
                    lats.append((time.perf_counter() - ts) * 1000.0)
            arr = np.asarray(lats)
            cuda_fp16 = {
                "available": True,
                "nom_fp16_mean_ms": float(np.mean(arr)),
                "nom_fp16_p99_ms": float(np.percentile(arr, 99)),
                "nom_fp16_max_diff": diff16,
            }
            print(f"  [CUDA FP16 Nom] mean={cuda_fp16['nom_fp16_mean_ms']:.3f}ms P99={cuda_fp16['nom_fp16_p99_ms']:.3f}ms diff={diff16:.2e}")
        except Exception as exc:
            cuda_fp16 = {"available": False, "error": str(exc)}

    out = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "platform": hw,
        "torch_version": torch.__version__,
        "bare_torch_rss": bare_info,
        "isolated_torch_memory": torch_mem,
        "onnx_runtime": onnx_results,
        "cuda_fp16": cuda_fp16,
    }
    if args.output.strip().lower() == "auto":
        out_path = REPO_ROOT / "edge_deploy" / "results" / f"edge_memory_onnx_{hw['board_tag']}.json"
    else:
        out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved memory & ONNX results -> {out_path}")


if __name__ == "__main__":
    main()
