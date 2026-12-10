"""Evaluate a released checkpoint on withheld cells and a continuous test stream."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
if os.name == "nt":
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from edge_deploy.edge_runtime import AstuteEdgeDeployer, load_checkpoint_compat
from scripts.run_pilots_v3 import eval_counterfactual_v3
from src.data import evaluate_counterfactual_recovery, get_clean_counterfactual_spans, load_dataset
from src.models.models_v3 import build_model_v3


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["hai23", "batadal"], default="hai23")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stream", action="store_true", help="Also replay the complete test stream.")
    args = parser.parse_args()
    torch.set_num_threads(1)
    checkpoint = ROOT / "checkpoints" / f"astute_edit_{args.dataset}.pt"
    config = load_checkpoint_compat(checkpoint)
    data = load_dataset(args.dataset, mode="full", scaler_type="robust")
    model = build_model_v3("AstuteEditMamba_v3", n_channels=config["n_channels"],
                           d_joint=config["d_joint"], n_layers=config["n_layers"],
                           bank_size=config["bank_size"], top_k=config["top_k"],
                           trim_beta=config["trim_beta"]).eval()
    model.load_state_dict(config["model_state_dict"])
    with torch.inference_mode():
        recovery = eval_counterfactual_v3(model, data)
    cf = get_clean_counterfactual_spans(data, span_lengths=(4, 16, 32), window_len=64,
                                        n_windows=200, seed=42)
    truth = cf["windows_clean"]
    mask = cf["masks"]
    persistence = truth.copy()
    for i, (start, stop) in enumerate(cf["span_bounds"]):
        persistence[i, start:stop] = np.where(mask[i, start:stop],
                                              truth[i, start - 1], truth[i, start:stop])
    last_value = evaluate_counterfactual_recovery(truth, persistence, mask, cf["span_lengths"],
                                                   scaler=data["meta"]["scaler"])
    result = {"checkpoint": checkpoint.name, "sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
              "training_source": config.get("trained_on"), "window_selection_seed": 42,
              "masked_recovery": recovery, "last_observed": last_value}
    if args.stream:
        edge = AstuteEdgeDeployer(checkpoint, checkpoint.with_stem(checkpoint.stem + "_nom_jit"),
                                  checkpoint.with_stem(checkpoint.stem + "_wcet_jit"), num_threads=1)
        labels = data["y_test"]
        channel_labels = data["y_channel_test"]
        scores = np.empty(len(labels))
        gates = np.zeros(len(labels), dtype=bool)
        changes = 0
        for t, x in enumerate(data["X_test"]):
            step = edge.step(x)
            scores[t], gates[t] = step["score"], step["gate"]
            kept = step["channel_gate"] == 0
            changes += np.count_nonzero(step["x_sanitized"][kept] != x[kept])
            if (t + 1) % 50000 == 0:
                print(f"Replayed {t + 1} / {len(labels)}", flush=True)
        result["frozen_stream"] = {"test_ticks": len(labels), "positive_ticks": int(labels.sum()),
                                   "average_precision": float(average_precision_score(labels, scores)),
                                   "auroc": float(roc_auc_score(labels, scores)),
                                   "cfir": float(gates[labels == 0].mean()),
                                   "changed_kept_entries": int(changes)}
        if channel_labels is not None:
            result["frozen_stream"]["annotated_target_ticks"] = int(np.any(channel_labels, axis=1).sum())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()
