# AstuteEdit

Official implementation for **"Selective Sensor Data Repair Under Telemetry and Memory Corruption in Industrial IoT"**.

AstuteEdit is a lightweight inline sensor data repair framework for Industrial Internet of Things (IIoT) edge gateways. It identifies suspect channels as each packet arrives, replaces only flagged entries using zero-diagonal spatial peer estimation, masked selective state-space recursion with causal rollback, and Byzantine-resilient episodic donor consensus, and forwards healthy measurements unchanged under damped online conformal risk control.

---

## Repository Structure

```text
AstuteEdit/
├── src/                # Core AstuteEdit model, masked selective SSM, episodic consensus, online CRC, baselines, and data loaders
├── edge_deploy/        # Single-step O(1)-in-L TorchScript/ONNX runtime and ARM64/Jetson/RPi 5B hardware benchmarks
├── scripts/            # Benchmark evaluation, controlled corruption repair, ablation, sensitivity, and figure scripts
├── checkpoints/        # Pre-exported FP32 checkpoints, TorchScript/ONNX single-step edge bundles, and default configs
├── data/               # Structured result ledgers for figure reproduction (place raw public datasets locally under data/)
├── tests/              # Verification suite for zero self-leakage, Byzantine consensus, and edge bundle parity
├── requirements.txt    # Python dependencies
└── LICENSE             # MIT License
```

---

## Default Architecture and Calibration Configuration

All benchmarks in the paper share a single fixed architecture and online calibration protocol, with channel thresholds and edit caps computed automatically from clean validation data:

| Component | Parameter | Default |
| :--- | :--- | :--- |
| Selective SSM backbone | Layers / Joint width (`d_joint`) / Conv kernel (`L_c`) / Min step (`tau_min`) | `2` / `24` / `4` / `1e-4` |
| Zero-diagonal peer estimator | Bilinear attention rank (`r`) | `12` |
| Episodic donor memory | Bank capacity (`M`) / Retrieved donors (`K`) / Trim count (`k_trim`) | `256` / `7` / `2` |
| Three-view residual scoring | Peer / temporal / arbitration weights; spread quantile | `0.50` / `0.25` / `0.25`; 95th pct |
| Stream pooling & channel selection | Top-5% (min 2) / plant mean weights; channel threshold; edit cap | `0.65` / `0.35`; 88th pct; `min(C, max(5, ceil(0.25C)))` |
| Damped online conformal gate | Budget (`alpha`) / step (`eta`) / physical anchor quantile / streak limit | `0.05` / `0.05` / 99th pct / `200` ticks |
| Local recalibration (no backprop) | Unlabeled startup ticks (cross-year HAI-22 -> HAI-23 transfer) | `5,000` ticks |

### Controlled Perturbation Benchmark Parameters (Table III & Poisoning Stress Tests)

| Experiment | Configuration Details |
| :--- | :--- |
| Perturbation scale (`sigma_c`) | Per-channel standard deviation from training data (clipped to `[0.25, 10]` in multi-attack tests) |
| BATADAL official test (`C = 43`, 2,089 h) | 200 frozen-replay windows (1–3 channels); 120 windows each for step bias (`±2.5–3.5 sigma_c`), slow ramp (`0 -> 3.5 sigma_c`), and 3-sensor coordinated spoofing |
| HAI-23.05 boiler (`C = 86`) | 120 clean test windows per family (99.9th-percentile clean validation gate); 1–2 channel step bias (`±2.5–3.5 sigma_c`), 24-tick slow ramp (amplitude sweep `1.5–10 sigma_c`), and 3-sensor coordinated spoofing |
| Donor-bank poisoning | 40% random bank-wide extreme-outlier poisoning + query-targeted 1–4 of 7 neighbor breakdown stress tests |

---

## Quick Start

### 1. Environment Setup

```bash
pip install -r requirements.txt
# Optional for standalone ONNX Runtime edge benchmarks:
pip install onnxruntime
```

### 2. Verify Core Properties and Edge Bundles

```bash
python tests/test_models_and_edge.py
```

This verifies exact zero direct peer self-leakage, Byzantine resilience under 40% donor-bank poisoning, and single-step constant-horizon TorchScript execution parity.

### 3. Embedded Edge Gateway Benchmarks (Jetson Orin Nano / Raspberry Pi 5B)

```bash
python edge_deploy/benchmark_all_baselines_edge.py --device cpu
python edge_deploy/benchmark_gateway_e2e.py --e2e-frames 12000
python edge_deploy/benchmark_memory_and_onnx.py
python edge_deploy/benchmark_dvfs_and_soak.py --soak-seconds 900
```

See [edge_deploy/README_EDGE.md](edge_deploy/README_EDGE.md) for ARM64 board setup and [checkpoints/README_CHECKPOINTS.md](checkpoints/README_CHECKPOINTS.md) for gradient-free local recalibration.

---

## Reproducing Benchmarks and Figures

1. **Public Datasets**: Download the public benchmarks and place them under `data/` (`hai-23.05`, `hai-22.04`, `batadal`, `lead1`). Expected folder structures are documented in `src/data/datasets.py`.
2. **Evaluation and Ablations**:
   ```bash
   python scripts/run_pilots_v3.py --dataset hai23 --mode full
   python scripts/run_v4_rigor.py --part all
   python scripts/run_new_2025_2026_baselines.py
   python scripts/run_multi_attack_gt_final.py
   python scripts/run_q1_ablations.py
   ```
3. **Regenerate Manuscript Figures**:
   ```bash
   python scripts/make_figures.py
   python edge_deploy/generate_edge_paper_assets.py
   ```

---

## Citation

```bibtex
@article{zhang2026astuteedit,
  author  = {Zhang, Mingyue and Tu, Haicheng and Lyu, Chengze and Wu, Duanpo},
  title   = {Selective Sensor Data Repair Under Telemetry and Memory Corruption in Industrial {IoT}},
  journal = {IEEE Internet of Things Journal},
  year    = {2026}
}
```
