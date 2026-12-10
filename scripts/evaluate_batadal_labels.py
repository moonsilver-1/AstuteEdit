"""Score the released BATADAL gateway under CSV flags and the published event times."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from edge_deploy.edge_runtime import AstuteEdgeDeployer
from src.data import load_dataset
from src.metrics import auprc, auroc, event_f1, vus_pr


def main():
    data = load_dataset("batadal", mode="full")
    raw = pd.read_csv(ROOT / "data/batadal/BATADAL_dataset04.csv")
    raw.columns = raw.columns.str.strip()
    flags = raw["ATT_FLAG"].to_numpy()[len(raw) // 2:]
    checkpoint = ROOT / "checkpoints/astute_edit_batadal.pt"
    edge = AstuteEdgeDeployer(checkpoint, checkpoint.with_name("astute_edit_batadal_nom_jit.pt"),
                              checkpoint.with_name("astute_edit_batadal_wcet_jit.pt"))
    scores, decisions = [], []
    for tick in data["X_test"]:
        step = edge.step(tick)
        scores.append(step["score"])
        decisions.append(step["gate"])
    gates = np.asarray(decisions)
    scores = np.asarray(scores)
    result = {"checkpoint": checkpoint.name, "test_hours": len(gates),
              "csv_positive": int((flags == 1).sum()), "csv_unlabeled": int((flags == -999).sum()),
              "event_hours_unflagged": int(((flags != 1) & (data["y_test"] == 1)).sum()),
              "flagged_hours_outside_events": int(((flags == 1) & (data["y_test"] == 0)).sum()),
              "protocols": {}}
    for name, labels in (("csv_flags", flags == 1), ("published_intervals", data["y_test"])):
        result["protocols"][name] = {"positive_hours": int(labels.sum()), "ap": auprc(labels, scores),
                                     "auroc": auroc(labels, scores), "vus_pr": vus_pr(labels, scores),
                                     "event_f1": event_f1(labels, gates)["event_f1"],
                                     "intervention_rate_on_negative_hours": float(gates[labels == 0].mean())}
    result["sources"] = ["https://www.batadal.net/data.html",
                         "https://www.batadal.net/images/Attacks_TrainingDataset2.png"]
    path = ROOT / "review/batadal-label-audit.json"
    path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(path)


if __name__ == "__main__":
    main()
