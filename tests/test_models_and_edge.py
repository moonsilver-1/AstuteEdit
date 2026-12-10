"""Verification tests for Zero-Self Physical Mixing, Byzantine Robustness,
TorchScript Edge Bundles, and Stateful Online CRC Streaming.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

if os.name == "nt":
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import torch
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from edge_deploy.edge_runtime import AstuteEdgeDeployer, AttackWCETEdgeStep, NominalEdgeStep
from src.models.models_v3 import build_model_v3, make_causal_windows
from src.models.conformal_edit import ConformalKeepEditGate


def test_causal_retrieval_uses_available_donors():
    model = build_model_v3("AstuteEditMamba_v3", n_channels=4, d_joint=8,
                           bank_size=8, top_k=7).eval()
    mem = model.memory
    with torch.no_grad():
        mem.bank_count.fill_(8)
        mem.bank_times.copy_(torch.arange(8))
        mem.bank_vals.copy_(torch.arange(8).reshape(-1, 1).expand(8, 4))
        state = torch.zeros(1, 3, 8)
        internal = torch.full((1, 3, 4), 2.5)
        residual = torch.zeros_like(internal)
        times = torch.tensor([[0., 1., 3.]])
        before = mem(state, internal, residual, query_times=times)
        # These future entries are legal for none of the three query times.
        mem.bank_vals[3:] += 300
        after = mem(state, internal, residual, query_times=times)
        for key in before:
            torch.testing.assert_close(after[key], before[key])
        torch.testing.assert_close(after["x_arb"][:, 0], internal[:, 0])
        assert torch.count_nonzero(after["arb_weight"][:, 0]) == 0
        assert torch.count_nonzero(after["donor_mad"][:, :2]) == 0


def test_gate_identity_with_damping_and_projection():
    gate = ConformalKeepEditGate(alpha=.5, eta=1)
    gate.calibrate(np.ones(8))
    gate.lambda_min, gate.lambda_max = .9, 1.1
    start = gate.lambda_t
    projection = damping = edits = 0.0
    for score, clean in [(5, False), (5, True), (0, True), (0, True)]:
        edit, _, used = gate.step(score, phys_clean_proxy=clean)
        step = edit - gate.alpha
        effective = .05 * step if not clean else step
        projection += gate.lambda_t - (used + effective)
        damping += step - effective
        edits += step
    np.testing.assert_allclose(edits, gate.lambda_t - start - projection + damping, atol=1e-12)
    gate.calibrate(np.array([np.nan]))
    assert gate.lambda_t == gate.lambda_init == 1.0
    assert (gate.lambda_min, gate.lambda_max) == (.1, 100.)
    assert len(gate.cal_buffer) == gate.consec_edits == 0


def test_edge_reset_replays_stream():
    prefix = REPO_ROOT / "checkpoints" / "astute_edit_skab"
    edge = AstuteEdgeDeployer(str(prefix) + ".pt", str(prefix) + "_nom_jit.pt",
                              str(prefix) + "_wcet_jit.pt", num_threads=1)
    ticks = np.random.default_rng(4).normal(size=(12, 8)).astype("float32")
    first = [edge.step(x) for x in ticks]
    edge.reset_state()
    for previous, x in zip(first, ticks):
        current = edge.step(x)
        for key in ("gate", "channel_gate", "x_sanitized", "lambda_t", "score"):
            np.testing.assert_array_equal(current[key], previous[key])


def test_windowed_sanitizer_restarts_at_file_boundaries():
    torch.manual_seed(5)
    rng = np.random.default_rng(5)
    model = build_model_v3("AstuteEditMamba_v3", n_channels=4, d_joint=8, n_layers=2).eval()
    model.build_bank_from_windows(torch.randn(12, 8, 4))
    first = rng.normal(15, 1, (16, 4)).astype(np.float32)
    second = rng.normal(0, 1, (11, 4)).astype(np.float32)
    options = dict(val_scores=np.linspace(0.1, 0.5, 32), window_len=8, causal_ema_alpha=0.1)
    first_times, second_times = np.arange(120, 136), np.arange(11)
    joined = model.sanitize_stream(np.concatenate((first, second)),
                                   query_times=np.r_[first_times, second_times],
                                   file_boundaries=[(0, 16), (16, 27)], **options)
    independent = model.sanitize_stream(second, query_times=second_times, **options)
    assert joined["gates"][:16].any()
    for key in joined:
        np.testing.assert_allclose(joined[key][16:], independent[key], err_msg=key)


def test_withheld_targets_never_reach_estimator(monkeypatch):
    from scripts import run_pilots_v3 as pilots
    truth = np.arange(24, dtype=np.float32).reshape(1, 6, 4)
    mask = np.zeros_like(truth, dtype=bool)
    mask[:, 2:4, 1] = True
    monkeypatch.setattr(pilots, "get_clean_counterfactual_spans", lambda *a, **kw: {
        "windows_clean": truth, "masks": mask, "span_lengths": [2]})
    monkeypatch.setattr(pilots, "evaluate_counterfactual_recovery", lambda **kw: kw)

    class RecordingModel(torch.nn.Linear):
        def _raw_view_outputs(self, x, keep_mask, last_step_only):
            np.testing.assert_array_equal(x, np.where(mask, 0, truth))
            np.testing.assert_array_equal(keep_mask, ~mask)
            return {"x_rec": x + 1}

    record = pilots.eval_counterfactual_v3(RecordingModel(1, 1), {"meta": {}})
    np.testing.assert_array_equal(record["windows_clean"], truth)
    np.testing.assert_array_equal(record["windows_pred"][mask], 1)


def test_hidden_values_do_not_change_memory_inputs(monkeypatch):
    from src.models import models_v3

    torch.manual_seed(42)
    model = build_model_v3("AstuteEditMamba_v3", n_channels=4, d_joint=8, n_layers=2).eval()
    truth = torch.randn(2, 16, 4)
    model.build_bank_from_windows(torch.randn(8, 16, 4))
    keep = torch.ones_like(truth)
    keep[:, -4:, 0] = 0
    changed = truth.masked_fill(keep == 0, 123.0)
    monkeypatch.setattr(models_v3, "_sample_span_keep_mask", lambda *args: keep)
    calls = []

    def record_inputs(module, args):
        calls.append(tuple(value.detach().clone() for value in args))

    hook = model.memory.register_forward_pre_hook(record_inputs)
    with torch.no_grad():
        model.compute_loss(truth)
        model.compute_loss(changed)
        assert len(calls) == 2
        for before, after in zip(*calls):
            torch.testing.assert_close(before, after)
        hook.remove()
        original = model._raw_view_outputs(truth, keep_mask=keep)
        perturbed = model._raw_view_outputs(changed, keep_mask=keep)
        torch.testing.assert_close(original["x_rec"], perturbed["x_rec"])


def test_zero_self_leakage() -> None:
    """Verify d x_phys[c] / d x[c] == 0 identically for all channels c."""
    torch.manual_seed(42)
    n_ch = 12
    mod = build_model_v3("AstuteEditMamba_v3", n_channels=n_ch, d_joint=16, n_layers=2).eval()
    x = torch.randn(2, 8, n_ch, requires_grad=True)
    _, x_phys = mod.backbone.cross_channel_physical(x)
    for c in range(n_ch):
        grad = torch.autograd.grad(x_phys[:, -1, c].sum(), x, retain_graph=True)[0]
        self_grad = float(grad[:, -1, c].abs().max().item())
        assert self_grad == 0.0, f"Self-leakage detected on channel {c}: {self_grad}"


def test_byzantine_trimmed_reweighted_immunity() -> None:
    """Verify trimmed_reweighted resists 40% extreme bank poisoning vs softmax."""
    torch.manual_seed(7)
    n_ch = 8
    mod = build_model_v3(
        "AstuteEditMamba_v3",
        n_channels=n_ch,
        d_joint=16,
        n_layers=2,
        bank_size=64,
        top_k=7,
        trim_beta=0.30,
    ).eval()
    x_clean = torch.randn(64, 16, n_ch) * 0.2
    mod.build_bank_from_windows(x_clean, max_entries=64)

    x_q = torch.randn(4, 4, n_ch) * 0.2
    h_q = torch.randn(4, 4, 16)
    p_res = torch.zeros(4, 4, n_ch)

    mod.memory.aggregation_mode = "trimmed_reweighted"
    clean_ret = mod.memory(h_q, x_q, p_res)["x_ret"].detach()

    mod.memory.poison_bank_fraction(0.40, scale=20.0, seed=42)
    robust_ret = mod.memory(h_q, x_q, p_res)["x_ret"].detach()
    mod.memory.aggregation_mode = "softmax"
    softmax_ret = mod.memory(h_q, x_q, p_res)["x_ret"].detach()

    err_robust = float((robust_ret - clean_ret).abs().mean().item())
    err_softmax = float((softmax_ret - clean_ret).abs().mean().item())
    assert err_robust < err_softmax, f"Expected robust < softmax, got {err_robust:.4f} vs {err_softmax:.4f}"


def test_exported_checkpoints_and_edge_deployer() -> None:
    """Verify all 4 exported checkpoints & frozen TorchScript bundles run 1-step O(1) inference."""
    ckpt_dir = REPO_ROOT / "checkpoints"
    for ds, n_ch in [("hai23", 86), ("batadal", 43), ("lead1", 84), ("skab", 8)]:
        ckpt_p = ckpt_dir / f"astute_edit_{ds}.pt"
        nom_p = ckpt_dir / f"astute_edit_{ds}_nom_jit.pt"
        wcet_p = ckpt_dir / f"astute_edit_{ds}_wcet_jit.pt"
        cfg_p = ckpt_dir / f"astute_edit_{ds}_config.json"
        assert ckpt_p.exists() and nom_p.exists() and wcet_p.exists() and cfg_p.exists(), f"Missing files for {ds}"
        cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
        assert cfg["n_channels"] == n_ch

        deployer = AstuteEdgeDeployer(ckpt_p, nom_p, wcet_p, num_threads=1)
        for t in range(5):
            x_tick = np.random.randn(n_ch).astype(np.float32) * (10.0 if t == 4 else 0.1)
            res = deployer.step(x_tick)
            assert res["x_sanitized"].shape == (n_ch,)
            assert res["gate"] in (0, 1)
            assert np.all(np.isfinite(res["x_sanitized"]))


if __name__ == "__main__":
    test_zero_self_leakage()
    test_byzantine_trimmed_reweighted_immunity()
    test_exported_checkpoints_and_edge_deployer()
    print("ALL TESTS PASSED!")
