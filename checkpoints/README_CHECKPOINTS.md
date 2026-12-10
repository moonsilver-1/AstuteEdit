# Pre-Exported Model Checkpoints & TorchScript Edge Bundles

This directory contains trained FP32 state-dict checkpoints (full benchmark splits, `seed=42`) and frozen TorchScript $O(1)$-step edge bundles (`NominalEdgeStep` for $g_t=0$ and `AttackWCETEdgeStep` for $g_t=1$) for all four multi-channel benchmark topologies (`model_configs.json` summarizes all 4):

| Dataset | Channels ($C$) | Architecture | Files |
| :--- | :---: | :--- | :--- |
| `hai23` | 86 | `AstuteEditMamba_v3` ($d_{\mathrm{joint}}=24, d_{\mathrm{rank}}=12, M=256, K=7$) | `astute_edit_hai23.pt`, `*_nom_jit.pt`, `*_wcet_jit.pt`, `*_config.json` |
| `batadal` | 43 | `AstuteEditMamba_v3` ($d_{\mathrm{joint}}=24, d_{\mathrm{rank}}=12, M=256, K=7$) | `astute_edit_batadal.pt`, `*_nom_jit.pt`, `*_wcet_jit.pt`, `*_config.json` |
| `lead1` | 84 | `AstuteEditMamba_v3` ($d_{\mathrm{joint}}=24, d_{\mathrm{rank}}=12, M=256, K=7$) | `astute_edit_lead1.pt`, `*_nom_jit.pt`, `*_wcet_jit.pt`, `*_config.json` |
| `skab` | 8 | `AstuteEditMamba_v3` ($d_{\mathrm{joint}}=24, d_{\mathrm{rank}}=12, M=256, K=7$) | `astute_edit_skab.pt`, `*_nom_jit.pt`, `*_wcet_jit.pt`, `*_config.json` |

## Re-Commissioning on a New Plant Stream (Zero-Backprop, < 1 s)
When deploying to a real plant or target dataset split, load the checkpoint and run closed-form commissioning on clean startup ticks `x_comm`:
```python
import torch
from src.models import build_model_v3, make_causal_windows

ckpt = torch.load("checkpoints/astute_edit_hai23.pt", map_location="cpu", weights_only=False)
model = build_model_v3("AstuteEditMamba_v3", n_channels=ckpt["n_channels"], d_joint=24, n_layers=2).eval()
model.load_state_dict(ckpt["model_state_dict"])
model.backbone.init_linear_invariant(x_comm, ridge_alpha=1.0)
wins = make_causal_windows(x_comm, window_len=32)
model.build_bank_from_windows(wins, max_entries=256)
model.fit_channel_calibration(wins)
```
Then regenerate the frozen TorchScript bundles with `python edge_deploy/export_checkpoints.py --from-checkpoints`.
