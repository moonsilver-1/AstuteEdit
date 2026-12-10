"""Replay clean windows with held sensor readings through a released gateway."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from edge_deploy.edge_runtime import AstuteEdgeDeployer
from src.data import get_clean_counterfactual_spans, load_dataset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["hai23", "batadal"], default="hai23")
    args = parser.parse_args()
    data = load_dataset(args.dataset, mode="full", scaler_type="robust")
    spans = get_clean_counterfactual_spans(data, seed=42)
    checkpoint = ROOT / "checkpoints" / f"astute_edit_{args.dataset}.pt"
    gateway = AstuteEdgeDeployer(checkpoint, checkpoint.with_stem(checkpoint.stem + "_nom_jit"),
                                 checkpoint.with_stem(checkpoint.stem + "_wcet_jit"))
    n_channels = len(data["channel_names"])
    target_count = np.zeros(n_channels, dtype=np.int64)
    persistence_error = np.zeros(n_channels)
    gateway_error = np.zeros(n_channels)
    peer_error = np.zeros(n_channels)
    # Define the strata from training observations before evaluating the test stream.
    two_level = np.array([np.unique(channel).size <= 2 for channel in data["X_train"].T])
    counts = {"cells": 0, "target_edits": 0, "peer_cells": 0, "peer_edits": 0,
              "actually_changed_targets": 0, "edits_on_changed_targets": 0}
    by_duration = {}
    for truth, mask, (start, stop) in zip(spans["windows_clean"], spans["masks"], spans["span_bounds"]):
        gateway.reset_state()
        duration = by_duration.setdefault(int(stop - start), {
            "windows": 0, "held_cells": 0, "forwarding_absolute_error": 0.0,
            "gateway_absolute_error": 0.0,
        })
        duration["windows"] += 1
        for t in range(stop):
            held = mask[t]
            received = np.where(held, truth[start - 1], truth[t])
            step = gateway.step(received)
            if t < start:
                continue
            edited = step["channel_gate"].astype(bool)
            changed = held & (received != truth[t])
            counts["cells"] += int(held.sum())
            counts["target_edits"] += int((held & edited).sum())
            counts["peer_cells"] += int((~held).sum())
            counts["peer_edits"] += int((~held & edited).sum())
            counts["actually_changed_targets"] += int(changed.sum())
            counts["edits_on_changed_targets"] += int((changed & edited).sum())
            target_count += held
            forward_abs = np.abs(received[held] - truth[t, held])
            repair_abs = np.abs(step["x_sanitized"][held] - truth[t, held])
            persistence_error[held] += forward_abs
            gateway_error[held] += repair_abs
            duration["held_cells"] += int(held.sum())
            duration["forwarding_absolute_error"] += float(forward_abs.sum(dtype=np.float64))
            duration["gateway_absolute_error"] += float(repair_abs.sum(dtype=np.float64))
            peer_error[~held] += np.abs(step["x_sanitized"][~held] - truth[t, ~held])
    groups = {}
    for name, selection in [("all", np.ones(n_channels, dtype=bool)),
                            ("at_most_two_training_values", two_level),
                            ("more_than_two_training_values", ~two_level)]:
        n = int(target_count[selection].sum())
        groups[name] = {
            "held_cells": n, "sampled_channels": int(np.count_nonzero(target_count[selection])),
            "persistence": float(persistence_error[selection].sum() / n) if n else None,
            "gateway": float(gateway_error[selection].sum() / n) if n else None,
        }
    record = {"dataset": "HAI-23.05" if args.dataset == "hai23" else "BATADAL",
              "window_seed": 42, "windows": len(spans["masks"]),
              "protocol": "Reset each window, warm up on its observed prefix, hold selected channels at their last observed value, conceal the mask from the gateway, score the held interval.",
              "counts": counts, "normalized_mae": {k: groups["all"][k] for k in ("persistence", "gateway")},
              "normalized_mae_by_training_levels": groups}
    record["held_targets_by_duration"] = {
        ticks: {"windows": values["windows"], "held_cells": values["held_cells"],
                "forwarding_mae": values["forwarding_absolute_error"] / values["held_cells"],
                "gateway_mae": values["gateway_absolute_error"] / values["held_cells"]}
        for ticks, values in sorted(by_duration.items())
    }
    cells = counts["cells"] + counts["peer_cells"]
    record["normalized_mae_all_channels_during_holds"] = {
        "persistence": float(persistence_error.sum() / cells),
        "gateway": float((gateway_error.sum() + peer_error.sum()) / cells),
    }
    record["normalized_mae_other_channels"] = float(peer_error.sum() / counts["peer_cells"])
    filename = "stale-reading-replay.json" if args.dataset == "hai23" else "stale-reading-batadal.json"
    path = ROOT / "review" / filename
    path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(path)


if __name__ == "__main__":
    main()
