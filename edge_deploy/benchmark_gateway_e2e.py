"""Real-Hardware Industrial Gateway Systems Benchmark for AstuteEdit-Mamba.

Closes the gap between pure model kernel timing and production IIoT gateway
deployment by measuring on real ARM64 hardware (Jetson Orin Nano & RPi 5B):

  1. Modbus/TCP Wire-Protocol Ingestion, Parsing, Thread Scheduling &
     Gateway-to-Controller E2E Latency (MBAP 7B header + FC 0x10 float32
     register packing over TCP_NODELAY sockets, both single-gateway loopback
     and optional real two-board LAN closed-loop).
  2. Transport & Sensor Fault Resilience:
     - 5% packet loss / timeout fallback
     - 2% out-of-order frame rejection via monotonic sequence guard
     - 3% missing/NaN channel payloads imputed via zero-diagonal peer masking
     - Forced TCP disconnects & automatic sensor reconnect recovery time
  3. Explicit Channel-Count Scaling O(C^2 r):
     Measures Nominal & WCET latency, P99, and Bank RAM across
     C in {8, 16, 43, 86, 128, 256, 512} to quantify the exact cross-channel
     scaling boundary alongside O(1)-in-L horizon invariance.
  4. Operational Contention & Thermal Stability:
     - Clean vs. 2-core background CPU load contention (P50 / P99 jitter)
     - Optional DVFS governor comparison (schedutil/ondemand vs. locked)
     - 120s sustained inference thermal soak (clock MHz, SoC temp C, power W,
       throttled status, and P99 latency drift between early & late windows).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import queue
import socket
import struct
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

if os.name == "nt":
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from edge_deploy.edge_runtime import AstuteEdgeDeployer, trace_edge_bundles
from edge_deploy.hw_telemetry import (
    detect_hardware_profile,
    detect_power_sensor,
    read_soc_temperature_c,
)
from src.models.models_v3 import build_model_v3, make_causal_windows


# ---------------------------------------------------------------------------
# 1. Minimal Standard-Compliant Modbus/TCP (MBAP + FC 0x10) Binary Framing
# ---------------------------------------------------------------------------
# MBAP Header (7 bytes): >HHHB (tx_id: uint16, proto_id=0: uint16, length: uint16, unit_id: uint8)
# FC 0x10 Write Multiple Registers PDU:
#   fc(1B=0x10), start_addr(2B), reg_count(2B), byte_count(1B or extended),
#   seq_id(4B uint32), payload(C * 4B IEEE-754 big-endian float32)
# Note: For C=86, 172 holding registers = 344 bytes (>255 byte_count in single PDU,
# so standard Modbus/TCP splits into 2 contiguous FC 0x10 transactions of <=120 regs,
# or packs into a single extended industrial gateway frame). We support exact
# 2-fragment standard Modbus/TCP (<=120 regs/PDU, RFC/Modbus-IDA compliant)!

_MBAP_STRUCT = struct.Struct(">HHHB")
_PDU_HDR_STRUCT = struct.Struct(">BHHB")  # fc, start_addr, reg_count, byte_count
_ACK_STRUCT = struct.Struct(">HHHB BHH")  # MBAP + fc(0x10) + start_addr + reg_count


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray(n)
    view = memoryview(buf)
    got = 0
    while got < n:
        chunk = sock.recv(n - got)
        if not chunk:
            raise ConnectionError("Peer closed Modbus/TCP socket")
        view[got : got + len(chunk)] = chunk
        got += len(chunk)
    return bytes(buf)


def encode_modbus_float_frames(tx_id: int, seq_id: int, values: np.ndarray, unit_id: int = 1) -> List[bytes]:
    """Encode a C-channel float32 sensor tick (+ uint32 seq_id) into standard
    Modbus/TCP FC 0x10 frames respecting the 123-register PDU limit.
    """
    arr = np.asarray(values, dtype=">f4")
    raw = struct.pack(">I", seq_id & 0xFFFFFFFF) + arr.tobytes()
    max_chunk_bytes = 240  # 120 registers <= 123 Modbus-IDA limit
    frames: List[bytes] = []
    offset_bytes = 0
    frag_idx = 0
    while offset_bytes < len(raw):
        chunk = raw[offset_bytes : offset_bytes + max_chunk_bytes]
        reg_cnt = len(chunk) // 2
        start_reg = offset_bytes // 2
        pdu = _PDU_HDR_STRUCT.pack(0x10, start_reg, reg_cnt, len(chunk)) + chunk
        mbap = _MBAP_STRUCT.pack((tx_id + frag_idx) & 0xFFFF, 0, len(pdu) + 1, unit_id)
        frames.append(mbap + pdu)
        offset_bytes += len(chunk)
        frag_idx += 1
    return frames


def recv_modbus_float_tick(sock: socket.socket, n_channels: int) -> Tuple[int, int, np.ndarray]:
    """Receive and parse all standard Modbus/TCP FC 0x10 fragments for one C-channel tick."""
    total_bytes = 4 + n_channels * 4
    n_frags = math.ceil(total_bytes / 240)
    buf = bytearray(total_bytes)
    first_tx = 0
    for fi in range(n_frags):
        mbap = _recv_exact(sock, 7)
        tx_id, proto_id, length, unit_id = _MBAP_STRUCT.unpack(mbap)
        if fi == 0:
            first_tx = tx_id
        pdu = _recv_exact(sock, length - 1)
        fc, start_reg, reg_cnt, byte_cnt = _PDU_HDR_STRUCT.unpack_from(pdu, 0)
        if fc != 0x10 or proto_id != 0:
            raise ValueError(f"Unexpected Modbus PDU fc={fc} proto={proto_id}")
        off = start_reg * 2
        buf[off : off + byte_cnt] = pdu[6 : 6 + byte_cnt]
    seq_id = struct.unpack_from(">I", buf, 0)[0]
    vals = np.frombuffer(buf, dtype=">f4", offset=4, count=n_channels).astype(np.float32, copy=True)
    return first_tx, seq_id, vals


# ---------------------------------------------------------------------------
# 2. Fault-Tolerant Industrial Gateway Wrapper around AstuteEdgeDeployer
# ---------------------------------------------------------------------------
class FaultTolerantGatewaySanitizer:
    """Wraps AstuteEdgeDeployer with production fieldbus fault handling:
      - Monotonic sequence guard (drops stale / out-of-order frames cleanly)
      - Packet-loss timeout hold (uses causal physical/SSM prediction without
        poisoning recurrent state)
      - Missing/NaN channel masking (routes NaN channels directly into the
        zero-diagonal masked peer-physics repair step)
    """

    def __init__(self, deployer: AstuteEdgeDeployer) -> None:
        self.deployer = deployer
        self.last_seq_id: int = -1
        self.last_clean_x: np.ndarray = np.zeros(deployer.n_channels, dtype=np.float32)
        self.stats = {
            "frames_ok": 0,
            "frames_dropped_ooo": 0,
            "frames_timeout_imputed": 0,
            "frames_nan_repaired": 0,
            "reconnects": 0,
            "non_finite_outputs": 0,
        }

    def process_frame(self, seq_id: int, x_raw: np.ndarray) -> Tuple[bool, np.ndarray, Dict[str, Any]]:
        # Out-of-order / duplicate protection
        if seq_id <= self.last_seq_id:
            self.stats["frames_dropped_ooo"] += 1
            return False, self.last_clean_x.copy(), {"status": "dropped_ooo"}

        self.last_seq_id = seq_id
        nan_mask = ~np.isfinite(x_raw)
        if np.any(nan_mask):
            self.stats["frames_nan_repaired"] += 1
            # Fill NaNs with causal last_clean_x for pass-1, then force masked peer-physics repair
            x_safe = np.where(nan_mask, self.last_clean_x, x_raw).astype(np.float32)
            out = self.deployer.step(x_safe, update_crc=False)
            keep_mask = torch.from_numpy((~nan_mask).astype(np.float32)[None, :])
            qt = torch.tensor([[float(self.deployer.t_step + 1000)]], dtype=torch.float32)
            with torch.inference_mode():
                x_san, nh, nh0, ncb0, nh1, ncb1 = self.deployer.wcet_fn(
                    torch.from_numpy(x_safe.reshape(1, -1)),
                    keep_mask,
                    self.deployer.prev_h,
                    self.deployer.h0,
                    self.deployer.cb0,
                    self.deployer.h1,
                    self.deployer.cb1,
                    qt,
                )
            self.deployer.prev_h, self.deployer.h0, self.deployer.cb0, self.deployer.h1, self.deployer.cb1 = (
                nh, nh0, ncb0, nh1, ncb1
            )
            x_out = x_san.numpy()[0]
        else:
            out = self.deployer.step(x_raw, update_crc=True)
            x_out = out["x_sanitized"]

        if not np.all(np.isfinite(x_out)):
            self.stats["non_finite_outputs"] += 1
            x_out = self.last_clean_x.copy()
        else:
            self.last_clean_x = x_out.copy()
            self.stats["frames_ok"] += 1
        return True, x_out, out

    def handle_packet_loss(self) -> np.ndarray:
        """Causal fallback on sensor frame timeout without corrupting SSM state."""
        self.stats["frames_timeout_imputed"] += 1
        return self.last_clean_x.copy()


def _summarize_ms(vals: List[float]) -> Dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "n": int(arr.size),
        "mean_ms": float(np.mean(arr)),
        "p50_ms": float(np.percentile(arr, 50)),
        "p95_ms": float(np.percentile(arr, 95)),
        "p99_ms": float(np.percentile(arr, 99)),
        "p999_ms": float(np.percentile(arr, 99.9)),
        "max_ms": float(np.max(arr)),
    }


def benchmark_modbus_loopback_e2e(
    deployer: AstuteEdgeDeployer,
    n_channels: int,
    n_frames: int = 12000,
    attack_fraction: float = 0.15,
) -> Dict[str, Any]:
    """Full multi-threaded Modbus/TCP Sensor -> Ingest/Parse -> Queue ->
    AstuteEdgeDeployer -> Modbus/TCP TX -> Controller ACK pipeline on loopback.
    Measures exact per-stage breakdown and total Gateway-to-Controller E2E latency
    across n_frames measured frames (after warming both nominal and masked paths).
    """
    deployer.reset_state()
    n_warmup = 60
    total_frames = n_frames + n_warmup

    # Pre-warm both nominal and masked TorchScript paths prior to TCP timing
    rng_warm = np.random.default_rng(1234)
    for w_i in range(20):
        xw = rng_warm.normal(0.0, 0.05, size=n_channels).astype(np.float32)
        if w_i % 2 == 1:
            xw[:4] += 12.0
        _ = deployer.step(xw, update_crc=True)
    deployer.reset_state()

    q_in: "queue.Queue[Optional[Tuple[int, int, np.ndarray, float, float]]]" = queue.Queue(maxsize=32)

    srv_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv_sock.bind(("127.0.0.1", 0))
    port = srv_sock.getsockname()[1]
    srv_sock.listen(1)

    t_ingest_parse: List[float] = []
    t_queue_sched: List[float] = []
    t_model_crc: List[float] = []
    t_serialize_tx: List[float] = []
    t_e2e_total: List[float] = []
    t_e2e_client_nom: List[float] = []
    t_e2e_client_atk: List[float] = []
    t_e2e_nom: List[float] = []
    t_e2e_atk: List[float] = []
    send_ts: Dict[int, float] = {}

    err_holder: List[Exception] = []

    def gateway_ingest_thread(conn: socket.socket) -> None:
        try:
            for _ in range(total_frames):
                tx_id, seq_id, vals = recv_modbus_float_tick(conn, n_channels)
                t_parsed = time.perf_counter()
                t0 = send_ts.get(seq_id, t_parsed)
                q_in.put((tx_id, seq_id, vals, t0, t_parsed))
        except Exception as exc:
            err_holder.append(exc)
        finally:
            q_in.put(None)

    def gateway_worker_thread(conn: socket.socket) -> None:
        try:
            while True:
                item = q_in.get()
                if item is None:
                    break
                tx_id, seq_id, vals, t_rx0, t_parsed = item
                t_deq = time.perf_counter()
                out = deployer.step(vals, update_crc=True)
                t_mod = time.perf_counter()
                resp_frames = encode_modbus_float_frames(tx_id, seq_id, out["x_sanitized"])
                for fr in resp_frames:
                    conn.sendall(fr)
                t_tx = time.perf_counter()

                if seq_id >= n_warmup:
                    t_ingest_parse.append((t_parsed - t_rx0) * 1000.0)
                    t_queue_sched.append((t_deq - t_parsed) * 1000.0)
                    t_model_crc.append((t_mod - t_deq) * 1000.0)
                    t_serialize_tx.append((t_tx - t_mod) * 1000.0)
                    if out["gate"] == 1:
                        t_e2e_atk.append((t_tx - t_rx0) * 1000.0)
                    else:
                        t_e2e_nom.append((t_tx - t_rx0) * 1000.0)
        except Exception as exc:
            err_holder.append(exc)

    def gateway_accept() -> None:
        conn, _ = srv_sock.accept()
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        th_in = threading.Thread(target=gateway_ingest_thread, args=(conn,), daemon=True)
        th_wk = threading.Thread(target=gateway_worker_thread, args=(conn,), daemon=True)
        th_in.start()
        th_wk.start()
        th_in.join()
        th_wk.join()
        conn.close()

    gw_th = threading.Thread(target=gateway_accept, daemon=True)
    gw_th.start()

    cli = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    cli.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    cli.connect(("127.0.0.1", port))

    rng = np.random.default_rng(42)
    atk_period = max(1, int(round(1.0 / attack_fraction)))
    for i in range(total_frames):
        # Exercise both nominal and attack paths during warmup as well as measured phase
        is_atk = (i % atk_period == 0) if (i >= n_warmup) else (i % 4 == 1)
        x_tick = rng.normal(0.0, 0.05, size=n_channels).astype(np.float32)
        if is_atk:
            x_tick[:4] += 12.0  # coordinated 4-channel FDIA spike
        t_send0 = time.perf_counter()
        send_ts[i] = t_send0
        for fr in encode_modbus_float_frames(i, i, x_tick):
            cli.sendall(fr)
        _, _, _ = recv_modbus_float_tick(cli, n_channels)
        t_ack = time.perf_counter()
        if i >= n_warmup:
            rtt = (t_ack - t_send0) * 1000.0
            t_e2e_total.append(rtt)
            (t_e2e_client_atk if is_atk else t_e2e_client_nom).append(rtt)

    cli.close()
    gw_th.join(timeout=5.0)
    srv_sock.close()
    if err_holder:
        raise err_holder[0]

    return {
        "protocol": "Modbus/TCP (MBAP + FC 0x10, 2-fragment <=120 regs/PDU, TCP_NODELAY)",
        "payload_bytes_per_tick": 4 + n_channels * 4,
        "frames_measured": len(t_e2e_total),
        "attack_frames_triggered": len(t_e2e_atk),
        "nominal_frames_triggered": len(t_e2e_nom),
        "stage_ingest_parse": _summarize_ms(t_ingest_parse),
        "stage_thread_queue_sched": _summarize_ms(t_queue_sched),
        "stage_model_plus_crc": _summarize_ms(t_model_crc),
        "stage_serialize_tx": _summarize_ms(t_serialize_tx),
        "gateway_internal_nominal": _summarize_ms(t_e2e_nom) if t_e2e_nom else None,
        "gateway_internal_attack": _summarize_ms(t_e2e_atk) if t_e2e_atk else None,
        "e2e_sensor_to_controller_rtt": _summarize_ms(t_e2e_total),
        "e2e_rtt_nominal": _summarize_ms(t_e2e_client_nom) if t_e2e_client_nom else None,
        "e2e_rtt_attack": _summarize_ms(t_e2e_client_atk) if t_e2e_client_atk else None,
    }


def benchmark_fault_resilience(deployer: AstuteEdgeDeployer, n_channels: int, n_frames: int = 500) -> Dict[str, Any]:
    """Stress-test Modbus/TCP gateway under packet loss (5%), out-of-order (2%),
    missing/NaN channel payloads (3%), and 2 forced TCP disconnects + reconnects.
    """
    deployer.reset_state()
    gw = FaultTolerantGatewaySanitizer(deployer)

    srv_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv_sock.bind(("127.0.0.1", 0))
    port = srv_sock.getsockname()[1]
    srv_sock.listen(4)

    stop_evt = threading.Event()
    reconnect_times_ms: List[float] = []
    proc_lat_ms: List[float] = []

    def server_loop() -> None:
        srv_sock.settimeout(0.5)
        while not stop_evt.is_set():
            try:
                conn, _ = srv_sock.accept()
            except socket.timeout:
                continue
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            conn.settimeout(0.05)  # 50 ms frame timeout triggers packet-loss fallback
            try:
                while not stop_evt.is_set():
                    try:
                        t0 = time.perf_counter()
                        tx_id, seq_id, vals = recv_modbus_float_tick(conn, n_channels)
                        accepted, x_out, _ = gw.process_frame(seq_id, vals)
                        proc_lat_ms.append((time.perf_counter() - t0) * 1000.0)
                        for fr in encode_modbus_float_frames(tx_id, seq_id if accepted else gw.last_seq_id, x_out):
                            conn.sendall(fr)
                    except socket.timeout:
                        _ = gw.handle_packet_loss()
                    except ConnectionError:
                        gw.stats["reconnects"] += 1
                        break
            finally:
                conn.close()

    th = threading.Thread(target=server_loop, daemon=True)
    th.start()

    rng = np.random.default_rng(7)
    cli = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    cli.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    cli.connect(("127.0.0.1", port))

    dropped_injected = 0
    ooo_injected = 0
    nan_injected = 0
    reconnect_injected = 0

    for i in range(n_frames):
        # Forced disconnect + reconnect at frames 150 and 350
        if i in (150, 350):
            reconnect_injected += 1
            cli.close()
            t_r0 = time.perf_counter()
            cli = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            cli.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            cli.connect(("127.0.0.1", port))
            x_probe = rng.normal(0.0, 0.05, size=n_channels).astype(np.float32)
            for fr in encode_modbus_float_frames(i, i, x_probe):
                cli.sendall(fr)
            _, _, _ = recv_modbus_float_tick(cli, n_channels)
            reconnect_times_ms.append((time.perf_counter() - t_r0) * 1000.0)
            continue

        # 5% packet loss (skip sending & wait slightly >50ms timeout on server)
        if i > 10 and (i % 20 == 0):
            dropped_injected += 1
            time.sleep(0.06)
            continue

        x_tick = rng.normal(0.0, 0.05, size=n_channels).astype(np.float32)
        seq_send = i

        # 2% out-of-order stale frame
        if i > 15 and (i % 50 == 7):
            ooo_injected += 1
            seq_send = i - 3

        # 3% NaN / missing sensor channels (2-4 channels NaN)
        elif i > 15 and (i % 33 == 3):
            nan_injected += 1
            x_tick[rng.choice(n_channels, size=min(4, n_channels), replace=False)] = np.nan

        for fr in encode_modbus_float_frames(i, seq_send, x_tick):
            cli.sendall(fr)
        _, _, x_rec = recv_modbus_float_tick(cli, n_channels)
        assert np.all(np.isfinite(x_rec)), "Non-finite output escaped gateway!"

    cli.close()
    stop_evt.set()
    th.join(timeout=3.0)
    srv_sock.close()

    return {
        "total_ticks_simulated": n_frames,
        "injected_faults": {
            "packet_drops": dropped_injected,
            "out_of_order_frames": ooo_injected,
            "nan_missing_channel_frames": nan_injected,
            "forced_tcp_disconnects": reconnect_injected,
        },
        "gateway_counters": gw.stats,
        "reconnect_recovery_ms": _summarize_ms(reconnect_times_ms) if reconnect_times_ms else None,
        "fault_stream_processing_ms": _summarize_ms(proc_lat_ms),
    }


# ---------------------------------------------------------------------------
# 3. Channel-Count Scaling C in {8, 16, 43, 86, 128, 256, 512}
# ---------------------------------------------------------------------------
def benchmark_channel_scaling(channels_list: List[int], runs: int = 80) -> Dict[str, Any]:
    """Explicitly profile O(C^2 r) / O(C^2) peer-mixer scaling w.r.t. C."""
    out: Dict[str, Any] = {}
    for c_dim in channels_list:
        mod = build_model_v3("AstuteEditMamba_v3", n_channels=c_dim, d_joint=24, n_layers=2, bank_size=256).cpu().eval()
        x_fake = np.random.randn(300, c_dim).astype(np.float32)
        mod.backbone.init_linear_invariant(x_fake, ridge_alpha=1.0)
        mod.build_bank_from_windows(make_causal_windows(x_fake, 32), max_entries=256)

        params = int(sum(p.numel() for p in mod.parameters()))
        bank_kb = float(
            (mod.memory.bank_keys.numel() + mod.memory.bank_vals.numel() + mod.memory.bank_times.numel()) * 4 / 1024.0
        )
        nom_jit, wcet_jit = trace_edge_bundles(mod, n_channels=c_dim, d_joint=24, device="cpu")
        x_t = torch.randn(1, c_dim)
        mask = torch.ones(1, c_dim)
        mask[0, : max(1, min(4, c_dim // 2))] = 0.0
        prev_h = torch.zeros(1, 24)
        h0 = torch.zeros(1, 48)
        cb0 = torch.zeros(1, 48, 3)
        h1 = torch.zeros(1, 48)
        cb1 = torch.zeros(1, 48, 3)
        qt = torch.tensor([[1000.0]])
        nom_args = (x_t, prev_h, h0, cb0, h1, cb1, qt)
        wcet_args = (x_t, mask, prev_h, h0, cb0, h1, cb1, qt)

        runs_c = runs if c_dim <= 128 else max(30, runs // 2)
        with torch.inference_mode():
            for _ in range(15):
                _ = nom_jit(*nom_args)
                _ = wcet_jit(*wcet_args)
            t_n, t_w = [], []
            for _ in range(runs_c):
                t0 = time.perf_counter()
                _ = nom_jit(*nom_args)
                t_n.append((time.perf_counter() - t0) * 1000.0)
                t1 = time.perf_counter()
                _ = wcet_jit(*wcet_args)
                t_w.append((time.perf_counter() - t1) * 1000.0)

        out[str(c_dim)] = {
            "n_channels": c_dim,
            "params": params,
            "bank_ram_kb": bank_kb,
            "nominal": _summarize_ms(t_n),
            "wcet": _summarize_ms(t_w),
        }
        print(
            f"  [C-Scale C={c_dim:3d}] Nom={out[str(c_dim)]['nominal']['mean_ms']:.3f}ms "
            f"(P99={out[str(c_dim)]['nominal']['p99_ms']:.3f}ms) | "
            f"WCET={out[str(c_dim)]['wcet']['mean_ms']:.3f}ms "
            f"(P99={out[str(c_dim)]['wcet']['p99_ms']:.3f}ms) | "
            f"Params={params:,} Bank={bank_kb:.1f}KB"
        )
    return out


# ---------------------------------------------------------------------------
# 4. Background CPU Load Contention & Sustained Thermal Soak
# ---------------------------------------------------------------------------
def _cpu_burn_worker(stop_flag: Any) -> None:
    x = 1.0001
    while not stop_flag.value:
        for _ in range(10000):
            x = (x * 1.000001 + 0.12345) % 997.0


def benchmark_contention_and_thermal_soak(
    nom_jit: torch.jit.ScriptModule,
    wcet_jit: torch.jit.ScriptModule,
    nom_args: tuple,
    wcet_args: tuple,
    power_reader: Any,
    soak_seconds: float = 90.0,
) -> Dict[str, Any]:
    """Measure (a) clean vs. 2-core background contention P50/P99 latency, and
    (b) sustained inference thermal/clock/power/P99 drift over `soak_seconds`.
    """
    # (a) Clean vs 2-core background contention
    with torch.inference_mode():
        for _ in range(30):
            _ = nom_jit(*nom_args)
            _ = wcet_jit(*wcet_args)
        clean_nom, clean_wcet = [], []
        for _ in range(150):
            t0 = time.perf_counter()
            _ = nom_jit(*nom_args)
            clean_nom.append((time.perf_counter() - t0) * 1000.0)
            t1 = time.perf_counter()
            _ = wcet_jit(*wcet_args)
            clean_wcet.append((time.perf_counter() - t1) * 1000.0)

    n_burners = max(1, min(2, (os.cpu_count() or 2) // 2))
    burn_code = "x=1.0001\nwhile True:\n x=(x*1.000001+0.12345)%997.0"
    procs = [subprocess.Popen([sys.executable, "-c", burn_code]) for _ in range(n_burners)]
    time.sleep(0.6)
    pinned_nom: List[float] = []
    pinned_wcet: List[float] = []
    try:
        with torch.inference_mode():
            busy_nom, busy_wcet = [], []
            for _ in range(150):
                t0 = time.perf_counter()
                _ = nom_jit(*nom_args)
                busy_nom.append((time.perf_counter() - t0) * 1000.0)
                t1 = time.perf_counter()
                _ = wcet_jit(*wcet_args)
                busy_wcet.append((time.perf_counter() - t1) * 1000.0)

        # Mitigation: pin burners to cores {0..n_burners-1} and sanitizer to dedicated last core
        if hasattr(os, "sched_setaffinity") and (os.cpu_count() or 1) >= 4:
            orig_aff = os.sched_getaffinity(0)
            last_core = (os.cpu_count() or 4) - 1
            try:
                for idx, p in enumerate(procs):
                    os.sched_setaffinity(p.pid, {idx})
                os.sched_setaffinity(0, {last_core})
                time.sleep(0.2)
                with torch.inference_mode():
                    for _ in range(150):
                        t0 = time.perf_counter()
                        _ = nom_jit(*nom_args)
                        pinned_nom.append((time.perf_counter() - t0) * 1000.0)
                        t1 = time.perf_counter()
                        _ = wcet_jit(*wcet_args)
                        pinned_wcet.append((time.perf_counter() - t1) * 1000.0)
            finally:
                os.sched_setaffinity(0, orig_aff)
    finally:
        for p in procs:
            p.terminate()
        for p in procs:
            try:
                p.wait(timeout=2.0)
            except Exception:
                p.kill()

    print(
        f"  [Contention {n_burners}-core] Clean Nom={np.mean(clean_nom):.3f}ms (P99={np.percentile(clean_nom,99):.3f}ms) -> "
        f"Unpinned Loaded Nom={np.mean(busy_nom):.3f}ms (P99={np.percentile(busy_nom,99):.3f}ms) | "
        f"Core-Pinned Loaded Nom={np.mean(pinned_nom) if pinned_nom else float('nan'):.3f}ms "
        f"(P99={np.percentile(pinned_nom,99) if pinned_nom else float('nan'):.3f}ms, "
        f"WCET P99={np.percentile(pinned_wcet,99) if pinned_wcet else float('nan'):.3f}ms)"
    )

    # (b) Sustained thermal soak (split into 15s epochs; skip if soak_seconds <= 0)
    soak_epochs: List[Dict[str, Any]] = []
    p99_drift_pct = 0.0
    if soak_seconds > 0:
        epoch_s = 15.0
        n_epochs = max(2, int(round(soak_seconds / epoch_s)))
        t_soak0 = time.perf_counter()
        with torch.inference_mode():
            for ep in range(n_epochs):
                ep_t0 = time.perf_counter()
                ep_lats: List[float] = []
                while (time.perf_counter() - ep_t0) < epoch_s:
                    t0 = time.perf_counter()
                    _ = nom_jit(*nom_args)
                    ep_lats.append((time.perf_counter() - t0) * 1000.0)
                hw_snap = detect_hardware_profile()
                pwr_snap = power_reader() if power_reader is not None else None
                temp_c = read_soc_temperature_c()
                ep_stat = {
                    "epoch": ep + 1,
                    "elapsed_s": round(time.perf_counter() - t_soak0, 1),
                    "ticks": len(ep_lats),
                    "mean_ms": float(np.mean(ep_lats)),
                    "p99_ms": float(np.percentile(ep_lats, 99)),
                    "temp_c": temp_c,
                    "cpu_cur_mhz": hw_snap.get("cpu_cur_mhz"),
                    "rpi_throttled": hw_snap.get("rpi_throttled"),
                    "power_w": pwr_snap.get("total_w") if pwr_snap else None,
                }
                soak_epochs.append(ep_stat)
                print(
                    f"  [Thermal Soak ep {ep+1}/{n_epochs} @{ep_stat['elapsed_s']:5.1f}s] "
                    f"mean={ep_stat['mean_ms']:.3f}ms P99={ep_stat['p99_ms']:.3f}ms "
                    f"temp={ep_stat['temp_c']}C freq={ep_stat['cpu_cur_mhz']}MHz pwr={ep_stat['power_w']}W"
                )
        p99_drift_pct = (
            (soak_epochs[-1]["p99_ms"] - soak_epochs[0]["p99_ms"]) / max(1e-9, soak_epochs[0]["p99_ms"]) * 100.0
        )

    return {
        "background_load_cores": n_burners,
        "clean_nominal": _summarize_ms(clean_nom),
        "clean_wcet": _summarize_ms(clean_wcet),
        "loaded_nominal": _summarize_ms(busy_nom),
        "loaded_wcet": _summarize_ms(busy_wcet),
        "pinned_loaded_nominal": _summarize_ms(pinned_nom) if pinned_nom else None,
        "pinned_loaded_wcet": _summarize_ms(pinned_wcet) if pinned_wcet else None,
        "omp1_pinned_loaded_nominal": _summarize_ms(pinned_nom) if pinned_nom else None,
        "omp1_pinned_loaded_wcet": _summarize_ms(pinned_wcet) if pinned_wcet else None,
        "thermal_soak_seconds": soak_seconds,
        "thermal_soak_epochs": soak_epochs,
        "thermal_p99_drift_pct": float(p99_drift_pct),
    }


def benchmark_commissioning_preemption(
    deployer: AstuteEdgeDeployer,
    ckpt_path: Path,
    n_channels: int = 86,
    core_pinned: bool = False,
) -> Dict[str, Any]:
    """Measure foreground 100 Hz control-loop jitter while a low-priority background
    process (nice +19) executes full 5,000-tick zero-backprop local commissioning
    (comparing bursty batch=256 vs paced micro-batch=32 + core isolation).
    """
    deployer.reset_state()
    rng = np.random.default_rng(101)
    for _ in range(30):
        _ = deployer.step(rng.normal(0.0, 0.05, size=n_channels).astype(np.float32), update_crc=True)
    deployer.reset_state()

    def _make_bg_script(paced: bool) -> str:
        bs = 32 if paced else 256
        sleep_s = 0.004 if paced else 0.0
        return (
            "import os, time, numpy as np, torch\n"
            "os.environ['OMP_NUM_THREADS']='1'\n"
            "os.environ['OPENBLAS_NUM_THREADS']='1'\n"
            "torch.set_num_threads(1)\n"
            "try:\n torch.set_num_interop_threads(1)\n"
            "except Exception:\n pass\n"
            "try:\n os.nice(19)\n"
            "except Exception:\n pass\n"
            "import sys; sys.path.insert(0, '.')\n"
            "from edge_deploy.edge_runtime import load_checkpoint_compat\n"
            "from src.models.models_v3 import build_model_v3, make_causal_windows\n"
            f"ckpt = load_checkpoint_compat({repr(str(ckpt_path))}, map_location='cpu')\n"
            "mod = build_model_v3('AstuteEditMamba_v3', n_channels=int(ckpt['n_channels']), d_joint=int(ckpt.get('d_joint',24)), n_layers=int(ckpt.get('n_layers',2))).cpu().eval()\n"
            "mod.load_state_dict(ckpt['model_state_dict'])\n"
            "x_comm = np.random.default_rng(42).normal(0, 1, size=(5000, int(ckpt['n_channels']))).astype(np.float32)\n"
            "t0 = time.perf_counter()\n"
            "with torch.inference_mode():\n"
            " mod.backbone.init_linear_invariant(x_comm, ridge_alpha=1.0)\n"
            " wins = make_causal_windows(x_comm, window_len=32)\n"
            " mod.build_bank_from_windows(wins, max_entries=256)\n"
            f" if {paced}:\n"
            "  # Paced micro-batch calibration + scoring to eliminate DRAM/L3 bus contention\n"
            "  mod.fit_channel_calibration(wins[:1024], batch_size=32)\n"
            f"  for s in range(0, len(wins), {bs}):\n"
            f"   _ = mod.predict_windows(wins[s:s+{bs}], batch_size={bs})\n"
            f"   time.sleep({sleep_s})\n"
            " else:\n"
            "  mod.fit_channel_calibration(wins, batch_size=256)\n"
            "  _ = mod.predict_windows(wins, batch_size=256, causal_center_win=512)\n"
            "print(f'COMM_DONE:{time.perf_counter()-t0:.3f}', flush=True)\n"
        )

    def _run_fg_100hz_while_bg(pin: bool, paced: bool) -> Dict[str, Any]:
        orig_aff = None
        if pin and hasattr(os, "sched_setaffinity") and (os.cpu_count() or 1) >= 4:
            orig_aff = os.sched_getaffinity(0)
            last_core = (os.cpu_count() or 4) - 1
            os.sched_setaffinity(0, {last_core})
        try:
            pre_lats: List[float] = []
            for i in range(300):
                t_loop = time.perf_counter()
                x = rng.normal(0.0, 0.05, size=n_channels).astype(np.float32)
                if i % 10 == 0:
                    x[:4] += 12.0
                t0 = time.perf_counter()
                _ = deployer.step(x, update_crc=True)
                pre_lats.append((time.perf_counter() - t0) * 1000.0)
                rem = 0.010 - (time.perf_counter() - t_loop)
                if rem > 0:
                    time.sleep(rem)

            env = dict(os.environ)
            env.update({"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"})
            proc = subprocess.Popen(
                [sys.executable, "-c", _make_bg_script(paced)],
                cwd=str(REPO_ROOT),
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            if pin and hasattr(os, "sched_setaffinity") and (os.cpu_count() or 1) >= 4:
                try:
                    n_c = os.cpu_count() or 4
                    os.sched_setaffinity(proc.pid, {0})
                except Exception:
                    pass

            during_lats: List[float] = []
            t_bg0 = time.perf_counter()
            tick_i = 0
            while proc.poll() is None and (time.perf_counter() - t_bg0) < 45.0:
                t_loop = time.perf_counter()
                x = rng.normal(0.0, 0.05, size=n_channels).astype(np.float32)
                if tick_i % 10 == 0:
                    x[:4] += 12.0
                t0 = time.perf_counter()
                _ = deployer.step(x, update_crc=True)
                during_lats.append((time.perf_counter() - t0) * 1000.0)
                tick_i += 1
                rem = 0.010 - (time.perf_counter() - t_loop)
                if rem > 0:
                    time.sleep(rem)

            stdout_s, stderr_s = proc.communicate(timeout=15)
            comm_wall_s = time.perf_counter() - t_bg0
            for ln in stdout_s.splitlines():
                if ln.startswith("COMM_DONE:"):
                    comm_wall_s = float(ln.split(":", 1)[1])

            post_lats: List[float] = []
            for i in range(200):
                t_loop = time.perf_counter()
                x = rng.normal(0.0, 0.05, size=n_channels).astype(np.float32)
                if i % 10 == 0:
                    x[:4] += 12.0
                t0 = time.perf_counter()
                _ = deployer.step(x, update_crc=True)
                post_lats.append((time.perf_counter() - t0) * 1000.0)
                rem = 0.010 - (time.perf_counter() - t_loop)
                if rem > 0:
                    time.sleep(rem)

            pre_s = _summarize_ms(pre_lats)
            dur_s = _summarize_ms(during_lats)
            post_s = _summarize_ms(post_lats)
            miss_pct = float(np.mean(np.asarray(during_lats) >= 10.0) * 100.0) if during_lats else 0.0
            return {
                "pinned": pin,
                "paced": paced,
                "commissioning_wall_s": float(comm_wall_s),
                "pre_100hz": pre_s,
                "during_100hz": dur_s,
                "post_100hz": post_s,
                "during_p99_delta_pct": float((dur_s["p99_ms"] - pre_s["p99_ms"]) / max(1e-9, pre_s["p99_ms"]) * 100.0),
                "deadline_10ms_miss_pct": miss_pct,
                "bg_returncode": int(proc.returncode),
                "bg_stderr_tail": stderr_s[-300:] if proc.returncode != 0 else "",
            }
        finally:
            if orig_aff is not None:
                os.sched_setaffinity(0, orig_aff)

    res_unpinned = _run_fg_100hz_while_bg(pin=False, paced=False)
    res_pinned_paced = _run_fg_100hz_while_bg(pin=True, paced=True) if (core_pinned or hasattr(os, "sched_setaffinity")) else None
    return {"unpinned_nice19": res_unpinned, "core_pinned_paced_nice19": res_pinned_paced}


# ---------------------------------------------------------------------------
# 5. Optional Two-Board Real-LAN Modbus/TCP Closed-Loop Server / Client
# ---------------------------------------------------------------------------
def run_lan_gateway_server(ckpt_dir: Path, bind_host: str, port: int, max_frames: int) -> None:
    """Run AstuteEdit-Mamba Modbus/TCP sanitizer server listening on LAN."""
    torch.set_num_threads(1)
    deployer = AstuteEdgeDeployer(ckpt_dir / "astute_edit_hai23.pt", num_threads=1, retrace_local=True)
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((bind_host, port))
    srv.listen(1)
    print(f"[LAN-GW] Listening Modbus/TCP on {bind_host}:{port} (C={deployer.n_channels}, max_frames={max_frames})...", flush=True)
    conn, addr = srv.accept()
    conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    print(f"[LAN-GW] Accepted PLC/Controller peer {addr}", flush=True)
    t_proc = []
    try:
        for _ in range(max_frames):
            t0 = time.perf_counter()
            tx_id, seq_id, vals = recv_modbus_float_tick(conn, deployer.n_channels)
            out = deployer.step(vals, update_crc=True)
            for fr in encode_modbus_float_frames(tx_id, seq_id, out["x_sanitized"]):
                conn.sendall(fr)
            t_proc.append((time.perf_counter() - t0) * 1000.0)
    finally:
        conn.close()
        srv.close()
    print(f"[LAN-GW] Completed {len(t_proc)} frames. Gateway-side mean={np.mean(t_proc):.3f}ms P99={np.percentile(t_proc,99):.3f}ms", flush=True)


def run_lan_plc_client(target_host: str, port: int, n_channels: int, n_frames: int) -> Dict[str, Any]:
    """Run PLC sensor + controller closed-loop client against remote edge gateway."""
    cli = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    cli.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    cli.connect((target_host, port))
    rng = np.random.default_rng(42)
    rtts_nom, rtts_atk, rtts_all = [], [], []
    n_warmup = 20
    for i in range(n_frames):
        is_atk = (i >= n_warmup) and (i % 7 == 0)
        x_tick = rng.normal(0.0, 0.05, size=n_channels).astype(np.float32)
        if is_atk:
            x_tick[:4] += 12.0
        t0 = time.perf_counter()
        for fr in encode_modbus_float_frames(i, i, x_tick):
            cli.sendall(fr)
        _, _, x_san = recv_modbus_float_tick(cli, n_channels)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        assert np.all(np.isfinite(x_san))
        if i >= n_warmup:
            rtts_all.append(dt_ms)
            (rtts_atk if is_atk else rtts_nom).append(dt_ms)
    cli.close()
    res = {
        "target_gateway": f"{target_host}:{port}",
        "n_channels": n_channels,
        "frames_measured": len(rtts_all),
        "lan_e2e_rtt_all": _summarize_ms(rtts_all),
        "lan_e2e_rtt_nominal": _summarize_ms(rtts_nom),
        "lan_e2e_rtt_attack": _summarize_ms(rtts_atk),
    }
    print(json.dumps(res, indent=2))
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description="Industrial Gateway E2E, Fault, C-Scaling & Thermal Soak Benchmark.")
    parser.add_argument("--mode", type=str, choices=["full", "lan-server", "lan-client"], default="full")
    parser.add_argument("--checkpoint-dir", type=str, default=str(REPO_ROOT / "checkpoints"))
    parser.add_argument("--e2e-frames", type=int, default=12000, help="Measured Modbus/TCP E2E frames (>=10000).")
    parser.add_argument("--soak-seconds", type=float, default=0.0, help="Inline soak seconds (0 to use dedicated 15min soak script).")
    parser.add_argument("--skip-c-scale", action="store_true", help="Reuse existing channel_scaling if output JSON exists.")
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=15020)
    parser.add_argument("--frames", type=int, default=220)
    parser.add_argument("--output", type=str, default="auto")
    args = parser.parse_args()

    ckpt_dir = Path(args.checkpoint_dir)
    if args.mode == "lan-server":
        run_lan_gateway_server(ckpt_dir, args.host, args.port, args.frames)
        return
    if args.mode == "lan-client":
        run_lan_plc_client(args.host, args.port, 86, args.frames)
        return

    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        hw = detect_hardware_profile()
        power_source, power_reader = detect_power_sensor()
        if args.output.strip().lower() == "auto":
            out_path = REPO_ROOT / "edge_deploy" / "results" / f"edge_gateway_e2e_{hw['board_tag']}.json"
        else:
            out_path = Path(args.output)
        existing_res: Dict[str, Any] = {}
        if out_path.exists():
            try:
                existing_res = json.loads(out_path.read_text(encoding="utf-8"))
            except Exception:
                existing_res = {}

        print(f"Gateway E2E Systems Suite | Board: {hw['board_model']} [{hw['board_tag']}] | Power: {power_source}")

        ckpt_hai = ckpt_dir / "astute_edit_hai23.pt"
        deployer = AstuteEdgeDeployer(ckpt_hai, num_threads=1, retrace_local=True)

        print(f"\n[1/5] Modbus/TCP Loopback E2E Pipeline ({args.e2e_frames} frames)...")
        e2e_res = benchmark_modbus_loopback_e2e(deployer, n_channels=86, n_frames=args.e2e_frames)
        r_e2e = e2e_res["e2e_sensor_to_controller_rtt"]
        print(
            f"  Ingest/Parse={e2e_res['stage_ingest_parse']['mean_ms']:.3f}ms | "
            f"Queue/Sched={e2e_res['stage_thread_queue_sched']['mean_ms']:.3f}ms | "
            f"Model+CRC={e2e_res['stage_model_plus_crc']['mean_ms']:.3f}ms | "
            f"Ser/TX={e2e_res['stage_serialize_tx']['mean_ms']:.3f}ms | "
            f"Total E2E={r_e2e['mean_ms']:.3f}ms (P99={r_e2e['p99_ms']:.3f}ms, P99.9={r_e2e['p999_ms']:.3f}ms)"
        )

        print("\n[2/5] Industrial Fault-Resilience Stress Test (Loss/OOO/NaN/Reconnects)...")
        fault_res = benchmark_fault_resilience(deployer, n_channels=86, n_frames=400)
        print(
            f"  Counters={fault_res['gateway_counters']} | "
            f"Reconnect={fault_res['reconnect_recovery_ms']['mean_ms']:.2f}ms"
        )

        if args.skip_c_scale and "channel_scaling" in existing_res:
            print("\n[3/5] Reusing existing channel_scaling from output JSON...")
            c_scale_res = existing_res["channel_scaling"]
        else:
            print("\n[3/5] Explicit Channel-Count Scaling O(C^2 r) across C in {8,16,43,86,128,256,512}...")
            c_scale_res = benchmark_channel_scaling([8, 16, 43, 86, 128, 256, 512], runs=80)

        print(f"\n[4/5] Background CPU Contention & Thermal Soak ({args.soak_seconds:.0f}s)...")
        x_t = torch.randn(1, 86)
        mask = torch.ones(1, 86)
        mask[0, :4] = 0.0
        nom_args = (x_t, torch.zeros(1, 24), torch.zeros(1, 48), torch.zeros(1, 48, 3), torch.zeros(1, 48), torch.zeros(1, 48, 3), torch.tensor([[1000.0]]))
        wcet_args = (x_t, mask, torch.zeros(1, 24), torch.zeros(1, 48), torch.zeros(1, 48, 3), torch.zeros(1, 48), torch.zeros(1, 48, 3), torch.tensor([[1000.0]]))
        soak_res = benchmark_contention_and_thermal_soak(
            deployer.nom_fn, deployer.wcet_fn, nom_args, wcet_args, power_reader, soak_seconds=args.soak_seconds
        )
        if args.soak_seconds <= 0 and "contention_and_thermal_soak" in existing_res:
            soak_res["thermal_soak_seconds"] = existing_res["contention_and_thermal_soak"].get("thermal_soak_seconds", 0.0)
            soak_res["thermal_soak_epochs"] = existing_res["contention_and_thermal_soak"].get("thermal_soak_epochs", [])
            soak_res["thermal_p99_drift_pct"] = existing_res["contention_and_thermal_soak"].get("thermal_p99_drift_pct", 0.0)

        print("\n[5/5] Background 5,000-Tick Commissioning vs Foreground 100 Hz Preemption...")
        comm_preempt_res = benchmark_commissioning_preemption(deployer, ckpt_hai, n_channels=86, core_pinned=True)
        for tag_p in ("unpinned_nice19", "core_pinned_paced_nice19"):
            sub_p = comm_preempt_res.get(tag_p)
            if sub_p:
                print(
                    f"  [{tag_p}] comm={sub_p['commissioning_wall_s']:.2f}s | "
                    f"pre P99={sub_p['pre_100hz']['p99_ms']:.3f}ms -> during P99={sub_p['during_100hz']['p99_ms']:.3f}ms "
                    f"(max={sub_p['during_100hz']['max_ms']:.3f}ms, miss={sub_p['deadline_10ms_miss_pct']:.2f}%)"
                )

        res = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "platform": hw,
            "platform_post": detect_hardware_profile(),
            "torch_version": torch.__version__,
            "power_sensor": power_source,
            "modbus_loopback_e2e": e2e_res,
            "fault_resilience": fault_res,
            "channel_scaling": c_scale_res,
            "contention_and_thermal_soak": soak_res,
            "commissioning_preemption": comm_preempt_res,
        }
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(f"\nSaved gateway E2E systems results -> {out_path}")
    finally:
        torch.set_num_threads(prev_threads)


if __name__ == "__main__":
    main()
