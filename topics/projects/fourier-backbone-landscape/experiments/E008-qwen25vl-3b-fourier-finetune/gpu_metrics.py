"""Summarize per-GPU NVIDIA samples and integrate board energy over complete update windows."""
import argparse
import csv
import ctypes
from datetime import datetime
import hashlib
import json
from pathlib import Path
import shlex
import time

import numpy as np


def sample_counters(output, cards, interval):
    """Sample board counters by physical NVML index, including across two PCIe groups."""
    import psutil

    nvml = ctypes.CDLL("libnvidia-ml.so.1")
    if nvml.nvmlInit_v2():
        raise RuntimeError("NVML initialization failed")
    handles = {}
    for card in cards:
        handle = ctypes.c_void_p()
        if nvml.nvmlDeviceGetHandleByIndex_v2(card, ctypes.byref(handle)):
            raise ValueError(f"Missing physical GPU {card}")
        handles[card] = handle
    psutil.cpu_percent()
    with output.open("x") as stream:
        while True:
            values = {}
            for card, handle in handles.items():
                rx, tx, energy = ctypes.c_uint(), ctypes.c_uint(), ctypes.c_ulonglong()
                rx_rc = nvml.nvmlDeviceGetPcieThroughput(handle, 1, ctypes.byref(rx))
                tx_rc = nvml.nvmlDeviceGetPcieThroughput(handle, 0, ctypes.byref(tx))
                energy_rc = nvml.nvmlDeviceGetTotalEnergyConsumption(handle, ctypes.byref(energy))
                values[card] = [rx.value if rx_rc == 0 else None, tx.value if tx_rc == 0 else None,
                                energy.value if energy_rc == 0 else None]
            print(json.dumps(dict(epoch=time.time(), host_cpu_pct=psutil.cpu_percent(),
                                  ram_available=psutil.virtual_memory().available,
                                  per_gpu_rx_kBps_tx_kBps_energy_mJ=values)), file=stream, flush=True)
            time.sleep(interval)


def series(path, cards, utc_offset):
    records = {card: [] for card in cards}
    with path.open() as stream:
        for row in csv.DictReader(stream, skipinitialspace=True):
            card = int(row["index"])
            if card in records:
                row["time"] = datetime.strptime(row["timestamp"] + utc_offset, "%Y/%m/%d %H:%M:%S.%f%z").timestamp()
                if records[card] and (records[card][-1]["time"] >= row["time"] or
                                      records[card][-1]["uuid"] != row["uuid"]):
                    raise ValueError(f"Out-of-order timestamps or changed GPU identity on card {card}")
                records[card].append(row)
    return records


def power_window(rows, start, stop):
    times = np.asarray([row["time"] for row in rows])
    if not len(times) or start < times[0] or stop > times[-1] or start >= stop:
        return None
    lo = max(times.searchsorted(start, side="right") - 1, 0)
    hi = min(times.searchsorted(stop) + 1, len(rows))
    ts = times[lo:hi]
    if np.diff(ts).max(initial=0) > 3:
        return None
    try:
        watts = np.array([float(row["power.draw [W]"]) for row in rows[lo:hi]])
    except ValueError:
        return None
    if not np.isfinite(watts).all():
        return None
    t = np.r_[start, ts[(ts > start) & (ts < stop)], stop]
    return float(np.trapz(np.interp(t, ts, watts), t) / 3600)


def board_window(rows, cards, start, stop):
    """NVML board counter deltas and PCIe sampling for the same host/step."""
    times = np.asarray([r["epoch"] for r in rows])
    if not len(times) or times[0] > start or times[-1] < stop:
        return {}
    lo = max(times.searchsorted(start, side="right") - 1, 0)
    hi = times.searchsorted(stop) + 1
    subset = rows[lo:hi]
    ts = times[lo:hi]
    if not (0 < np.diff(ts).min() and np.diff(ts).max() <= 3):
        return {}
    samples = [r["per_gpu_rx_kBps_tx_kBps_energy_mJ"] for r in subset]
    data = np.array([[row[str(i)] if isinstance(row, dict) else row[i] for i in cards]
                     for row in samples], dtype=float)
    counters = data[:, :, 2]
    result = {}
    if np.isfinite(counters).all() and (np.diff(counters, axis=0) >= 0).all():
        total = counters.sum(axis=1)
        result["nvml_gpu_Wh"] = float(np.diff(np.interp([start, stop], ts, total))[0] / 3600000)
        result["per_gpu_nvml_Wh"] = [
            float(np.diff(np.interp([start, stop], ts, col))[0] / 3600000) for col in counters.T
        ]
    for column, name in ((0, "sum_rx_kBps_mean"), (1, "sum_tx_kBps_mean")):
        if np.isfinite(data[:, :, column]).all():
            result[name] = float(data[:, :, column].sum(axis=1).mean())
    result["host_cpu_pct_mean"] = float(np.mean([r["host_cpu_pct"] for r in subset]))
    return result


def summary(folder, telemetry, board_counters=None):
    cmd = shlex.split((folder / "command.sh").read_text())
    cards = list(map(int, cmd[0].split("=")[1].split(",")))
    zone = folder / "gpu-utc-offset"
    records = series(telemetry, cards, zone.read_text().strip() if zone.exists() else "+0800")
    out = {"cards": {}, "update_windows": [], "telemetry_path": str(telemetry)}
    monitor = folder.with_suffix(".monitor.jsonl")
    if monitor.exists():
        observations = [json.loads(s)["ts"] for s in monitor.read_text().splitlines()]
        start, stop = min(observations), max(observations)
    else:
        start, stop = -float("inf"), float("inf")
    fields = {"power_W":"power.draw [W]", "gpu_util_pct":"utilization.gpu [%]",
              "memory_util_pct":"utilization.memory [%]", "temperature_C":"temperature.gpu",
              "fan_pct":"fan.speed [%]", "sm_clock_MHz":"clocks.current.sm [MHz]",
              "memory_clock_MHz":"clocks.current.memory [MHz]", "used_MiB":"memory.used [MiB]",
              "power_limit_W":"power.limit [W]", "pcie_gen":"pcie.link.gen.current",
              "pcie_width":"pcie.link.width.current"}
    for card, all_rows in records.items():
        rows = [r for r in all_rows if start <= r["time"] <= stop]
        if not rows:
            continue
        obs = {"uuid":rows[0]["uuid"], "pci_bus_id":rows[0]["pci.bus_id"], "n":len(rows), "start_epoch":rows[0]["time"],
               "stop_epoch":rows[-1]["time"], "pstates":sorted({r["pstate"] for r in rows}),
               "throttle_bitmasks": sorted({
                   r.get("clocks_event_reasons.active") or r["clocks_throttle_reasons.active"]
                   for r in rows
               })}
        for field, name in fields.items():
            vals = [float(r[name]) for r in rows if r[name] not in {"[N/A]", "N/A"}]
            if vals:
                obs[field] = {"mean":float(np.mean(vals)), "max":max(vals)}
        out["cards"][card] = obs
    board = [json.loads(l) for l in board_counters.open()] if board_counters else []
    steps = {}
    for rank_log in folder.glob("probe-rank-*.jsonl"):
        for line in rank_log.read_text().splitlines():
            ev = json.loads(line)
            if ev["event"] == "probe_step_end" and "started_epoch" in ev:
                steps.setdefault(ev["step"], []).append(ev)
    for step, evs in sorted(steps.items()):
        if {ev["rank"] for ev in evs} != set(range(len(cards))):
            continue
        start = min(ev["started_epoch"] for ev in evs)
        stop = max(ev["ended_epoch"] for ev in evs)
        wh = [power_window(records[card], start, stop) for card in cards]
        ids = sorted(i for e in evs for i in e["row_ids"] if i is not None)
        assert len(ids) == len(set(ids))
        changed = all(any((e["master_abs_max_delta"][k] or 0)>0 for e in evs) for k in ("vit","merger","llm"))
        energy = sum(wh) if None not in wh else None
        targets = sum(e["assistant_targets"] for e in evs)
        out["update_windows"].append(dict(step=step, start_epoch=start, end_epoch=stop, seconds=stop-start,
            real_rows=len(ids),targets=targets,real_rows_per_s=len(ids)/(stop-start),targets_per_s=targets/(stop-start),
            source_set_sha256=hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
            weight_update=changed and all(not e["overflow"] for e in evs), gpu_Wh=energy,per_gpu_Wh=wh,
            gpu_Wh_per_real_row=energy/len(ids) if energy is not None else None,
            **board_window(board, cards, start, stop)))
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("attempt", type=Path)
    parser.add_argument("--telemetry", type=Path)
    parser.add_argument("--board-counters", type=Path)
    parser.add_argument("--sample-cards", help="Comma-separated physical GPU indices to monitor")
    parser.add_argument("--interval", type=int, default=1)
    args = parser.parse_args()
    if args.sample_cards:
        if args.interval < 1:
            parser.error("--interval must be at least one second")
        sample_counters(args.attempt / "pcie-host.jsonl", list(map(int, args.sample_cards.split(","))), args.interval)
    else:
        counters = args.board_counters or args.attempt / "pcie-host.jsonl"
        print(json.dumps(summary(args.attempt, args.telemetry or args.attempt / "gpu-telemetry.csv",
                                 counters if counters.is_file() else None), indent=2))
