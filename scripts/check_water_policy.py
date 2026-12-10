"""Replay three sensor fault shapes and verify the hold policy over local Modbus/TCP."""
import hashlib
import json
import os
from pathlib import Path
import platform
import socket
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from edge_deploy.benchmark_gateway_e2e import encode_modbus_float_frames, recv_modbus_float_tick
from scripts.evaluate_water_external import official_data, fit_peer_ridge
from edge_deploy.edge_runtime import AstuteEdgeDeployer
from src.data import load_dataset, get_clean_counterfactual_spans


class HoldOutput:
    def __init__(self, gateway):
        self.gateway = gateway
        self.reset()

    def reset(self):
        self.gateway.reset_state()
        self.previous = None
        self.run = np.zeros(self.gateway.n_channels, dtype=int)

    def step(self, row):
        self.run = np.where(row == self.previous, self.run + 1, 1) if self.previous is not None else np.ones_like(self.run)
        self.previous = row.copy()
        candidate = self.gateway.step(row)["x_sanitized"]
        return np.where(self.run >= 3, candidate, row), candidate, self.run >= 3


def cpu_name():
    if os.name == "nt":
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    return platform.processor() or platform.machine()


def inputs(truth, mask, start, stop, shape, signs):
    rows = truth[:stop].copy()
    if shape == "hold":
        return np.where(mask[:stop], truth[start-1], rows)
    # One training-normalized unit, fixed before scoring; paired signs and windows.
    amplitude = np.ones(stop - start) if shape == "offset" else np.arange(1, stop-start+1) / (stop-start)
    rows[start:] += (mask[start:stop] * signs * amplitude[:, None]).astype(rows.dtype)
    return rows


def totals(outputs, truth, mask):
    error = np.abs(outputs-truth)
    return np.array([error[mask].sum(dtype=np.float64), error[~mask].sum(dtype=np.float64)])


def fault_shapes(windows, continuous, policy, weights, bias, thresholds):
    names = ("forward", "gateway", "repeat_gateway", "repeat_ridge")
    reports = {}
    for shape in ("hold", "offset", "ramp"):
        sums = np.zeros((4, 2))
        counts = np.zeros(2, dtype=int)
        records = []
        for origin, truth, mask, start, stop in windows:
            if np.any(mask[start] & ~continuous):
                continue
            signs = np.random.default_rng(42 + origin).choice([-1, 1], size=truth.shape[1])
            rows = inputs(truth, mask, start, stop, shape, signs)
            policy.reset()
            errors = np.zeros_like(sums)
            for t, row in enumerate(rows):
                filtered, direct, repeated = policy.step(row)
                if t < start:
                    continue
                ridge = weights @ row + bias
                ridge_out = np.where(repeated & (np.abs(row-ridge) > thresholds), ridge, row)
                for i, output in enumerate((row, direct, filtered, ridge_out)):
                    errors[i] += totals(output, truth[t], mask[t])
            counts += [mask[start:stop].sum(), (~mask[start:stop]).sum()]
            sums += errors
            records.append({"origin": origin, "absolute_errors": errors.tolist()})
        reports[shape] = {"counts": counts.tolist(), "windows": records, "mae": {
            name: {"target": a[0]/counts[0], "healthy": a[1]/counts[1], "packet": a.sum()/counts.sum()}
            for name, a in zip(names, sums)}}
    return reports


def timed_delivery(windows, policy):
    """Time the actual values sent and scored, including both encoding/decoding paths."""
    width = policy.gateway.n_channels
    totals_by_window = []
    delays = []
    digest = hashlib.sha256()
    with socket.socket() as listener, ThreadPoolExecutor(max_workers=1) as worker:
        listener.bind(("127.0.0.1", 0))
        listener.listen(1)
        listener.settimeout(30)

        def serve():
            torch.set_num_threads(1)
            with listener.accept()[0] as conn:
                conn.settimeout(30)
                conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                for _, _, _, _, stop in windows:
                    policy.reset()
                    for _ in range(stop):
                        tx, seq, row = recv_modbus_float_tick(conn, width)
                        output, _, _ = policy.step(row)
                        for frame in encode_modbus_float_frames(tx, seq, output):
                            conn.sendall(frame)

        server = worker.submit(serve)
        with socket.create_connection(listener.getsockname(), timeout=30) as client:
            client.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            seq = 0
            for origin, truth, mask, start, stop in windows:
                rows = inputs(truth, mask, start, stop, "hold", None)
                errors = np.zeros(2)
                for t, row in enumerate(rows):
                    before = time.perf_counter_ns()
                    for frame in encode_modbus_float_frames(seq, seq, row):
                        client.sendall(frame)
                    _, reply, delivered = recv_modbus_float_tick(client, width)
                    elapsed = (time.perf_counter_ns()-before)/1e6
                    assert reply == seq
                    seq += 1
                    if t >= start:
                        delays.append(elapsed)
                        errors += totals(delivered, truth[t], mask[t])
                        digest.update(delivered.astype("<f4").tobytes())
                totals_by_window.append({"origin": origin, "absolute_errors": errors.tolist()})
        server.result()
    return {"cpu": cpu_name(), "platform": platform.platform(), "torch": str(torch.__version__),
            "threads": 1, "channels": width, "frames_including_prefixes": seq,
            "scored_frames": len(delays), "median_ms": float(np.median(delays)),
            "p99_ms": float(np.percentile(delays, 99)), "rtt_ms": delays,
            "delivered_sha256": digest.hexdigest(), "windows": totals_by_window}


def main():
    data = load_dataset("batadal", mode="full", scaler_type="robust")
    official = official_data(data, ROOT/"data/batadal/BATADAL_official_test.csv")
    spans = get_clean_counterfactual_spans(official, seed=42)
    windows = [(int(i), x, m, int(a), int(b)) for i, x, m, (a, b) in zip(
        spans["window_starts"], spans["windows_clean"], spans["masks"], spans["span_bounds"])]
    train = data["X_train"]
    continuous = np.array([len(np.unique(col)) > 2 for col in train.T])
    weights, bias = fit_peer_ridge(train)
    clean = data["X_val"][data["y_val"] == 0]
    thresholds = np.quantile(np.abs(clean - (clean @ weights.T + bias)), 0.95, axis=0)
    base = ROOT/"checkpoints/astute_edit_batadal.pt"
    policy = HoldOutput(AstuteEdgeDeployer(base, base.with_stem(base.stem+"_nom_jit"),
                        base.with_stem(base.stem+"_wcet_jit"), num_threads=1))
    shapes = fault_shapes(windows, continuous, policy, weights, bias, thresholds)
    delivery = timed_delivery(windows, policy)
    archived = json.loads((ROOT/"review/water-external-replay.json").read_text())["official"]
    index = archived["method_order"].index("plateau_filtered_gateway")
    assert len(delivery["windows"]) == len(archived["windows"])
    for actual, expected in zip(delivery["windows"], archived["windows"]):
        assert actual["origin"] == expected["start"]
        np.testing.assert_allclose(actual["absolute_errors"], expected["abs_error"][index], rtol=1e-6, atol=1e-6)
    report = {"fault_shapes": shapes, "local_delivery": delivery}
    (ROOT/"review/water-policy-check.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf8")
    print({k: (len(v["windows"]), v["mae"]) for k,v in shapes.items()})
    print({k:v for k,v in delivery.items() if k not in ("windows", "rtt_ms")})


if __name__ == "__main__":
    main()
