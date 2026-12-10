"""Compare blind stale-reading repairs on the development split and the official BATADAL test."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.decomposition import PCA
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from edge_deploy.edge_runtime import AstuteEdgeDeployer
from src.data import get_clean_counterfactual_spans, load_dataset

# Inclusive intervals and durations from the organizers' Attacks_TestDataset.png.
EVENTS = (
    ("2017-01-16 09", "2017-01-19 06", 70),
    ("2017-01-30 08", "2017-02-02 00", 65),
    ("2017-02-09 03", "2017-02-10 09", 31),
    ("2017-02-12 01", "2017-02-13 07", 31),
    ("2017-02-24 05", "2017-02-28 08", 100),
    ("2017-03-10 14", "2017-03-13 21", 80),
    ("2017-03-25 20", "2017-03-27 01", 30),
)
METHODS = ("forward", "gateway", "ridge_same_gate", "plateau_ridge",
           "plateau_filtered_gateway", "ridge_at_filtered_gateway_sites", "plateau_pca")


def official_data(data, path):
    df = pd.read_csv(path)
    names = list(data["channel_names"])
    assert list(df.columns) == ["DATETIME", *names]
    ts = pd.to_datetime(df["DATETIME"], format="%d/%m/%y %H")
    assert ts.iloc[0] > pd.Timestamp(data["meta"]["test_time_range"][1])
    assert ts.diff().iloc[1:].eq(pd.Timedelta(hours=1)).all()
    labels = np.zeros(len(ts), dtype=int)
    for start, stop, hours in EVENTS:
        event = ts.between(pd.Timestamp(start), pd.Timestamp(stop))
        assert event.sum() == hours
        labels[event] = 1
    x = data["meta"]["scaler"].transform(df[names].to_numpy(dtype=np.float32))
    assert np.isfinite(x).all()
    return dict(data, X_test=x, y_test=labels)


def fit_peer_ridge(train):
    width = train.shape[1]
    weights = np.zeros((width, width))
    bias = np.empty(width)
    for channel in range(width):
        peers = np.arange(width) != channel
        reg = Ridge(alpha=1.).fit(train[:, peers].astype(np.float64), train[:, channel])
        weights[channel, peers] = reg.coef_
        bias[channel] = reg.intercept_
    return weights, bias


def fit_peer_pca(train):
    """Recover one missing coordinate by minimizing its squared PCA residual."""
    pca = PCA(n_components=0.95, svd_solver="full").fit(train.astype(np.float64))
    projection = pca.components_.T @ pca.components_
    residual_energy = 1 - np.diag(projection)
    if np.any(residual_energy < 1e-8):
        raise ValueError("A retained PCA direction makes a sensor unreconstructable.")
    weights = projection / residual_energy[:, None]
    np.fill_diagonal(weights, 0)
    return weights, pca.mean_ - weights @ pca.mean_, len(pca.components_)


def evaluate(data, gateway, weights, bias, thresholds, pca_weights, pca_bias, pca_thresholds):
    labels = data["y_test"]
    gateway.reset_state()
    scores, gates = [], []
    run = np.zeros(data["X_test"].shape[1], dtype=int)
    previous = None
    clean_edits = 0
    clean_ticks_changed = 0
    for row, label in zip(data["X_test"], labels):
        run = np.where(row == previous, run+1, 1) if previous is not None else np.ones_like(run)
        previous = row
        step = gateway.step(row)
        if label == 0:
            changed = (run >= 3) & (step["x_sanitized"] != row)
            clean_edits += np.count_nonzero(changed)
            clean_ticks_changed += int(changed.any())
        scores.append(step["score"])
        gates.append(step["gate"])
    spans = get_clean_counterfactual_spans(data, seed=42)
    # All overlapping windows from a contiguous clean run share its block.
    blocks = np.cumsum(np.diff(labels, prepend=0) < 0)
    records = []
    for truth, mask, (start, stop), origin in zip(
        spans["windows_clean"], spans["masks"], spans["span_bounds"], spans["window_starts"]
    ):
        assert not labels[origin:origin+len(truth)].any()
        gateway.reset_state()
        totals = np.zeros((len(METHODS), 2), dtype=float)
        edits = np.zeros_like(totals, dtype=int)
        cells = np.zeros(2, dtype=int)
        paired_sites = np.zeros(2, dtype=int)
        mask_digest = hashlib.sha256()
        run = np.zeros(truth.shape[1], dtype=int)
        previous = truth[0]
        for t in range(stop):
            held = mask[t]
            row = np.where(held, truth[start-1], truth[t])
            run = np.where(row == previous, run+1, 1)
            previous = row
            step = gateway.step(row)
            if t < start:
                continue
            prediction = weights @ row + bias
            gate = step["channel_gate"].astype(bool)
            kept = step["x_sanitized"]
            repeated = run >= 3
            plateau_gate = repeated & (np.abs(row-prediction) > thresholds)
            pca_prediction = pca_weights @ row + pca_bias
            pca_gate = repeated & (np.abs(row-pca_prediction) > pca_thresholds)
            # Both transmitted fills share the selector and the one gateway state trajectory.
            sites = repeated & gate
            mask_digest.update(np.packbits(sites).tobytes())
            paired_sites += [np.count_nonzero(sites & held), np.count_nonzero(sites & ~held)]
            assert np.array_equal(kept[~gate], row[~gate])
            outputs = np.stack((row, kept, np.where(gate, prediction, row),
                                np.where(plateau_gate, prediction, row),
                                np.where(sites, kept, row), np.where(sites, prediction, row),
                                np.where(pca_gate, pca_prediction, row)))
            absolute = np.abs(outputs-truth[t])
            for idx, selected in enumerate((held, ~held)):
                cells[idx] += int(selected.sum())
                totals[:, idx] += absolute[:, selected].sum(axis=1)
                edits[:, idx] += (outputs[:, selected] != row[selected]).sum(axis=1)
        records.append({"start": int(origin), "hold_start": int(start), "length": int(stop-start),
                        "channels": np.flatnonzero(mask[start]).tolist(), "block": int(blocks[origin]),
                        "cells": cells.tolist(), "abs_error": totals.tolist(), "changed": edits.tolist(),
                        "paired_sites": paired_sites.tolist(), "paired_mask_sha256": mask_digest.hexdigest()})
    absolute = np.array([r["abs_error"] for r in records])
    cells = np.array([r["cells"] for r in records])
    ids = np.array([r["block"] for r in records])
    summaries = {}
    for i, name in enumerate(METHODS):
        e = absolute[:, i, :].sum(axis=0)
        summaries[name] = {"target_mae": e[0]/cells[:, 0].sum(), "peer_mae": e[1]/cells[:, 1].sum(),
                           "all_mae": e.sum()/cells.sum()}
    leave_out = {}
    for block in np.unique(ids):
        e = absolute[ids != block, :, 0].sum(axis=0)
        leave_out[str(block)] = float(1-e[1]/e[0])
    return {"total_hours": len(labels), "positive_hours": int(labels.sum()),
            "continuous_ap": average_precision_score(labels, scores),
            "continuous_cfir": float(np.mean(np.asarray(gates)[labels == 0])),
            "filtered_clean_ticks_changed": clean_ticks_changed, "filtered_clean_cells_changed": clean_edits,
            "results": summaries, "method_order": METHODS,
            "target_gain_leave_one_clean_period_out": leave_out, "windows": records}


def main():
    data = load_dataset("batadal", mode="full", scaler_type="robust")
    folder = ROOT/"data"/"batadal"
    path = folder/"BATADAL_official_test.csv"
    official = official_data(data, path)
    weights, bias = fit_peer_ridge(data["X_train"])
    clean = data["X_val"][data["y_val"] == 0]
    thresholds = np.quantile(np.abs(clean - (clean @ weights.T + bias)), 0.95, axis=0)
    pca_weights, pca_bias, rank = fit_peer_pca(data["X_train"])
    pca_thresholds = np.quantile(np.abs(clean - (clean @ pca_weights.T + pca_bias)), 0.95, axis=0)
    base = ROOT/"checkpoints"/"astute_edit_batadal.pt"
    nominal = base.with_stem(base.stem+"_nom_jit")
    masked = base.with_stem(base.stem+"_wcet_jit")
    gateway = AstuteEdgeDeployer(base, nominal, masked, num_threads=1)
    report = {"source": "https://www.batadal.net/data.html",
              "sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                         for p in (base, nominal, masked, path, folder/"Attacks_OfficialTest.png")},
              "pca_rank": rank,
              "development": evaluate(data, gateway, weights, bias, thresholds, pca_weights, pca_bias, pca_thresholds),
              "official": evaluate(official, gateway, weights, bias, thresholds, pca_weights, pca_bias, pca_thresholds)}
    path = ROOT/"review"/"water-external-replay.json"
    path.write_text(json.dumps(report, indent=2)+"\n", encoding="utf8")
    for key in ("development", "official"):
        print(key,report[key]["results"], report[key]["target_gain_leave_one_clean_period_out"])


if __name__ == "__main__":
    main()
