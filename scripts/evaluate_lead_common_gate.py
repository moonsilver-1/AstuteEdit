"""Measure meter attribution for two estimators under the same decision rule."""
import json
import os
from pathlib import Path
import sys

if os.name == "nt":
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from edge_deploy.edge_runtime import load_checkpoint_compat
from scripts.run_pilots_v3 import set_seed
from scripts.run_v4_rigor import run_baseline_with_online_crc
from src.baselines import build_baseline
from src.data import eval_lead1_operational_impact, load_dataset
from src.metrics import auprc, event_f1
from src.models.models_v3 import build_model_v3, make_causal_windows


def main():
    torch.set_num_threads(1)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    set_seed(42)
    data = load_dataset("lead1", mode="full", scaler_type="robust")
    train, val, test = (data["X_"+key] for key in ("train","val","test"))
    labels, targets = data["y_test"], data["y_channel_test"]
    config = load_checkpoint_compat(ROOT/"checkpoints/astute_edit_lead1.pt")
    model = build_model_v3("AstuteEditMamba_v3", n_channels=config["n_channels"],
                           d_joint=config["d_joint"], n_layers=config["n_layers"],
                           bank_size=config["bank_size"], top_k=config["top_k"],
                           trim_beta=config["trim_beta"]).to(device).eval()
    model.load_state_dict(config["model_state_dict"])
    model.ch_stats = config["ch_stats"]
    model.ch_edit_thresh = config["ch_edit_thresh"]
    batches = []
    for split in (val,test):
        pred = model.predict_windows(make_causal_windows(split,32),batch_size=128)
        batches.append((pred["stream_scores"],pred["channel_scores"],pred["x_hat"]))
    views = {"AstuteEdit": batches}
    set_seed(42)
    baseline = build_baseline("SAITS", n_channels=train.shape[1], window_size=32, seed=42,
                              train_stride=1, epochs=15, batch_size=256, device=device)
    baseline.fit(train,x_val=val,y_val=data["y_val"])
    batches = []
    for split in (val,test):
        pred = baseline.predict(split)
        batches.append((pred["scores"],pred["channel_scores"],pred["recon"]))
    views["SAITS"] = batches
    raw = eval_lead1_operational_impact(data, test)
    report = {"device": device, "training_source": config["trained_on"], "test_hours": len(test),
              "positive_hours": int(labels.sum()), "raw_h1_rmse_kwh": raw["forecast_h1_rmse_raw_kwh"],
              "methods": {}}
    rank_hits = {}
    for name, ((vs,vc,_),(ts,tc,rec)) in views.items():
        result = run_baseline_with_online_crc(vs,ts,test,rec,vc,tc,data["y_val"],
                                               alpha=0.05,eta=0.05,center_win=336,center_q=0.20)
        gate = result["stream_gate"].astype(bool)
        first = np.argsort(-result["ch_scores_used"],axis=1)[:,0]
        hits = targets[np.arange(len(first)),first].astype(bool)
        rank_hits[name] = hits.astype(np.int64)
        positive = labels.astype(bool)
        report["methods"][name] = {"clean_hours": int((~positive).sum()),
                                   "clean_interventions": int(gate[~positive].sum()),
                                   "positive_rank_hits": int(hits.sum()),
                                   "positive_gate_and_rank_hits": int((gate & hits).sum()),
                                   "positive_rank_rate": float(hits[positive].mean()),
                                   "positive_gate_and_rank_rate": float((gate & hits)[positive].mean()),
                                   "average_precision": float(auprc(labels,result["scores_used"])),
                                   "event_f1": float(event_f1(labels,gate)["event_f1"])}
    # Rotate the same paired hourly outcomes together in circular week-long blocks.
    rng = np.random.default_rng(42)
    week = 168
    diff = rank_hits["AstuteEdit"] - rank_hits["SAITS"]
    bootstrap = []
    for _ in range(2000):
        starts = rng.integers(0, len(labels), size=int(np.ceil(len(labels)/week)))
        sample = ((starts[:,None] + np.arange(week)) % len(labels)).ravel()[:len(labels)]
        n_positive = labels[sample].sum()
        if n_positive:
            bootstrap.append(float(diff[sample].sum()/n_positive))
    report["paired_rank_difference"] = {
        "point": float(diff.sum()/labels.sum()), "block_hours": week, "resamples": len(bootstrap),
        "percentile_interval": np.quantile(bootstrap,[0.025,0.975]).tolist(),
        "scope": "Paired circular block resampling of test hours conditional on these fitted models and meters."
    }
    (ROOT/"review/lead-common-gate.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf8")
    print(report,flush=True)


if __name__ == "__main__":
    main()
