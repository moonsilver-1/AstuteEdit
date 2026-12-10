# Edge Deployment & Real-Hardware Benchmark Guide

Self-contained deployment and publication-grade hardware benchmarking suite for **AstuteEdit** on:
- **Raspberry Pi 5B (4GB RAM, ARM Cortex-A76 `aarch64`)**
- **NVIDIA Jetson Orin Nano (8GB RAM, ARM Cortex-A78AE + Ampere GPU, JetPack 5.x / 6.x)**
- **Generic ARM64 / x86-64 Linux & Windows hosts**

---

## 1. One-Command Deployment & Real-Hardware Benchmark (On Each Board)

Clone/pull this repository onto the target board and run `setup_and_run_edge.sh`:

```bash
git clone https://github.com/moonsilver-1/AstuteEdit.git
cd AstuteEdit
```

### A. Raspberry Pi 5B (4GB, 64-bit Raspberry Pi OS)
```bash
# (Optional, recommended for lowest P99 jitter) Lock ARM Cortex-A76 clock to performance governor:
echo performance | sudo tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor

# One-click setup + verification tests + full 4-dataset & horizon-scaling + PMIC power benchmark:
bash edge_deploy/setup_and_run_edge.sh          # Add --mirror if using Tsinghua PyPI mirror
```
- **Zero-sudo power telemetry**: Automatically samples DA9091 PMIC rails via `vcgencmd pmic_read_adc` (regulated board sum & `VDD_CORE`), `EXT5V` rail voltage, `vcgencmd get_throttled`, and SoC temperature.
- **Output**: `edge_deploy/results/edge_benchmark_rpi5b.json`

### B. NVIDIA Jetson Orin Nano (8GB, JetPack 5.x / 6.x)
```bash
# (Optional, recommended for repeatable paper benchmarks) Fix power mode & clocks:
sudo nvpmodel -m 0 && sudo jetson_clocks

# One-click verification + 1-thread ARM Cortex-A78AE CPU + Ampere CUDA FP32 + INA3221 power benchmark:
# (If using an existing conda/JetPack venv with CUDA PyTorch, append --no-venv)
bash edge_deploy/setup_and_run_edge.sh
```
- **Jetson PyTorch protection**: `setup_and_run_edge.sh` uses `--system-site-packages` and **never** overwrites JetPack's CUDA-enabled PyTorch with a CPU-only PyPI wheel.
- **Zero-sudo power telemetry**: Automatically reads INA3221 sysfs hwmon rails (`VDD_IN` module total, `VDD_CPU_GPU_CV`, `VDD_SOC`) and SoC thermal zones.
- **Output**: `edge_deploy/results/edge_benchmark_jetson_orin_nano.json`

> **Fast smoke test** (1 dataset, 50 runs, 2s power window): `bash edge_deploy/setup_and_run_edge.sh --quick`

---

## 2. What Gets Measured Automatically

1. **Cross-Version Safe $O(1)$ TorchScript Execution**: Automatically re-traces and freezes `NominalEdgeStep` ($g_t=0$) and `AttackWCETEdgeStep` ($g_t=1$) locally on the board's PyTorch version, verifying $\le 10^{-4}$ parity against eager `backbone.step_edge`.
2. **Real-Time Latency & Memory**: Single-thread (`torch.set_num_threads(1)`) Mean / P50 / P95 / P99 / Max latency (ms), end-to-end Online CRC latency (`AstuteEdgeDeployer`), Peak RSS (MB), Activation RAM (KB), and Episodic Bank RAM (KB) across `hai23` ($C=86$), `batadal` ($C=43$), `lead1` ($C=84$), and `skab` ($C=8$).
3. **Lookback Horizon Scaling ($L \in \{32, 64, 128, 256, 512\}$)**: Head-to-head comparison on `hai23` against `SAITS`, `AnomalyTransformer`, `TranAD`, `ModernTCN`, and `GDN`.
4. **Board-Level Power & Energy per Tick**: Idle vs. sustained inference power (W), total & incremental energy per tick (**mJ/tick**), and start/peak/end SoC temperature ($^\circ\text{C}$).
5. **Edge Zero-Backprop Commissioning**: Wall-clock CPU timing on 5,000 startup ticks (robust alignment + closed-form zero-diagonal Ridge invariant + 256-entry bank + upper-tail calibration).
6. **Jetson ARM CPU vs. Ampere CUDA GPU**: Auto-enabled on Jetson when CUDA is available (`--cuda-mode auto`).

---

## 3. Generate Cross-Board Markdown, IEEEtran LaTeX Tables & Vector Figure

After pulling or copying the JSON results from both boards into `edge_deploy/results/`, run:

```bash
python edge_deploy/generate_edge_report.py
```

This generates:
- `edge_deploy/results/edge_summary.md` — Cross-board Markdown summary
- `edge_deploy/results/edge_tables_ieeetran.tex` — Publication-grade IEEEtran `booktabs` LaTeX tables
- `edge_deploy/results/fig_edge_hardware_comparison.pdf` & `.png` (600 DPI) — Colorblind-safe vector comparison figure

---

## 4. Programmatic Tick-by-Tick Streaming Integration

To integrate stateful $O(1)$ sanitization directly into an industrial gateway pipeline (MQTT / Modbus / OPC-UA), import `AstuteEdgeDeployer` from [edge_runtime.py](edge_runtime.py):

```python
from edge_deploy.edge_runtime import AstuteEdgeDeployer

deployer = AstuteEdgeDeployer(
    ckpt_path="checkpoints/astute_edit_hai23.pt",
    nom_jit_path="checkpoints/astute_edit_hai23_nom_jit.pt",
    wcet_jit_path="checkpoints/astute_edit_hai23_wcet_jit.pt",
    num_threads=1,
)
out = deployer.step(x_sensor_tick_np)  # returns x_sanitized, gate, channel_gate, score, p_value, lambda_t
```
