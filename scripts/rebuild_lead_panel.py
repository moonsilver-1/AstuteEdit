"""Rebuild the 84-meter LEAD panel from the authors' labeled hourly release."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from edge_deploy.edge_runtime import load_checkpoint_compat
from src.data.datasets import _make_scaler

SOURCE = ("https://raw.githubusercontent.com/samy101/lead-dataset/"
          "20d4402ce6b7deeac50505c41fffb0dcdc26808a/data/lead1.0-small.zip")
SOURCE_SHA256 = "b0e34c66c0c4ce780b7bb19b199d33e19210675f16be102a5ac32d6b22e39d8f"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT/"data/lead1/sources/lead1.0-small.zip",
                        help=f"Authors' ZIP from {SOURCE}")
    args = parser.parse_args()
    if hashlib.sha256(args.source.read_bytes()).hexdigest() != SOURCE_SHA256:
        raise ValueError("LEAD source differs from the published archive")
    df = pd.read_csv(args.source, parse_dates=["timestamp"])
    ts = pd.date_range("2016-01-01", periods=8784, freq="h")
    readings = df.pivot(index="timestamp", columns="building_id", values="meter_reading").reindex(ts)
    labels = df.pivot(index="timestamp", columns="building_id", values="anomaly").reindex(ts)
    values = readings.ffill().bfill().astype("float32")
    labels = labels.fillna(0).astype("uint8")
    # The loader interpolates labeled anomalies inside the training split before fitting its scaler.
    train = values.iloc[:3648].mask(labels.iloc[:3648].eq(1)).interpolate(limit_direction="both")
    checkpoint = ROOT/"checkpoints/astute_edit_lead1.pt"
    bank = load_checkpoint_compat(checkpoint)["model_state_dict"]
    valid = bank["memory.bank_valid"].numpy()
    expected = bank["memory.bank_vals"].numpy()[valid]
    # The export bank stores the last reading of each 32-tick training window.
    hours = bank["memory.bank_times"].numpy()[valid].astype(int) + 31
    fingerprint = _make_scaler("robust").fit_transform(train.fillna(0).to_numpy())[hours]
    indices = []
    for feature in expected.T:
        candidates = np.flatnonzero((fingerprint == feature[:, None]).all(axis=0))
        if len(candidates) != 1:
            raise ValueError(f"Expected a unique exact meter match, found {len(candidates)}")
        indices.append(int(candidates[0]))
    if len(set(indices)) != len(indices):
        raise ValueError("Duplicate checkpoint channel match")
    ids = values.columns[indices].to_numpy()
    x = values.iloc[:,indices].to_numpy()
    y = labels.iloc[:,indices].to_numpy()
    if not np.isfinite(x).all():
        raise ValueError("Missing selected meter readings after alignment")
    payload = dict(X=x, Y=y, timestamps=ts.to_numpy(dtype="datetime64[h]").astype(str),
                   channel_names=ids.astype(str))
    output = ROOT/"data/lead1/lead1_panel84.npz"
    if output.exists():
        with np.load(output, allow_pickle=False) as existing:
            for k, v in payload.items():
                np.testing.assert_array_equal(existing[k], v)
    else:
        np.savez_compressed(output, **payload)
    report = {"source": SOURCE, "source_sha256": SOURCE_SHA256,
              "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
              "meter_ids_in_checkpoint_order": ids.tolist(), "exact_unique_matches": len(indices),
              "verified_values": int(expected.size), "n_hours": len(ts),
              "n_test_positive_hours": int(y[5112:].any(axis=1).sum()),
              "n_positive_test_cells": int(y[5112:].sum()), "n_test_cells": int(y[5112:].size),
              "raw_test_values_sha256": hashlib.sha256(x[5112:].copy(order="C").tobytes()).hexdigest(),
              "original_missing_cells": int(readings.iloc[:,indices].isna().sum().sum())}
    (ROOT/"review/lead-panel-verification.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf8")
    print(f"{len(ids)} meters, {expected.size} exact matches, {len(ts)} hourly rows")


if __name__ == "__main__":
    main()
