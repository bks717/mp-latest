"""Benchmark daily TCN and GRU streamflow models on approved USGS records."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch import nn

HISTORY = 30
LEADS = (1, 2, 3)
TRAIN_END = np.datetime64("2023-01-01")
TEST_START = np.datetime64("2024-01-01")


class StreamflowTCN(nn.Module):
    """Direct 1–3 day log-discharge changes from the past 30 daily observations."""

    def __init__(self):
        super().__init__()
        layers = []
        for channels, dilation in ((1, 1), (16, 2), (16, 4), (16, 8), (16, 16)):
            layers.extend((nn.Conv1d(channels, 16, kernel_size=2, dilation=dilation), nn.GELU()))
        self.features = nn.Sequential(*layers)
        self.head = nn.Linear(16, len(LEADS))

    def forward(self, history):
        # The stack's 32-day receptive field covers the 30 observed days.
        padded = nn.functional.pad(history[:, None, :], (32 - HISTORY, 0))
        return self.head(self.features(padded)[:, :, -1])


class StreamflowGRU(nn.Module):
    def __init__(self):
        super().__init__()
        self.recurrent = nn.GRU(1, 16, num_layers=2, batch_first=True)
        self.head = nn.Linear(16, len(LEADS))

    def forward(self, history):
        _, hidden = self.recurrent(history[:, :, None])
        return self.head(hidden[-1])


def daily_observations(csv_path):
    stations = defaultdict(dict)
    with csv_path.open(newline="") as file:
        for row in csv.DictReader(file):
            value = float(row["discharge_m3s"])
            if not np.isfinite(value) or value < 0:
                raise ValueError("Gauge observations must be finite and nonnegative.")
            station = stations[row["station"]]
            day = np.datetime64(row["date"], "D")
            if day in station:
                raise ValueError("Duplicate daily gauge observations.")
            station[day] = value
    return stations


def prepare_windows(stations, held_out):
    groups = defaultdict(list)
    for station, observations in sorted(stations.items()):
        dates = np.arange(min(observations), max(observations) + np.timedelta64(1, "D"))
        discharge = np.array([observations.get(date, np.nan) for date in dates])
        windows = np.lib.stride_tricks.sliding_window_view(discharge, HISTORY + max(LEADS))
        for window, first, last in zip(windows, dates, dates[HISTORY + max(LEADS) - 1:]):
            if not np.isfinite(window).all():
                continue
            if station in held_out:
                split = "held_out_gauges" if first >= TEST_START else None
            elif last < TRAIN_END:
                split = "training"
            elif first >= TRAIN_END and last < TEST_START:
                split = "validation"
            elif first >= TEST_START:
                split = "future_years"
            else:
                split = None
            if split:
                groups[split].append((station, window))
    return groups


def arrays(records):
    stations, windows = zip(*records)
    logged = np.log1p(np.stack(windows)).astype(np.float32)
    current = logged[:, HISTORY - 1:HISTORY]
    return np.array(stations), logged[:, :HISTORY] - current, logged[:, HISTORY:], current


def metrics(stations, actual, predictions):
    high = np.zeros(actual.shape, dtype=bool)
    for station in np.unique(stations):
        at_station = stations == station
        high[at_station] = actual[at_station] >= np.quantile(actual[at_station], .9, axis=0)
    return {
        name: {
            "mae_m3s": [round(float(value), 3) for value in np.abs(values - actual).mean(axis=0)],
            "log_rmse": [round(float(value), 4) for value in
                         np.sqrt(np.square(np.log1p(values) - np.log1p(actual)).mean(axis=0))],
            "top_decile_mae_m3s": [round(float(np.abs(values - actual)[high[:, i], i].mean()), 3)
                                   for i in range(len(LEADS))],
        }
        for name, values in predictions.items()
    }


def fit_network(architecture, x, y, current, vx, vy, vc):
    torch.manual_seed(42)
    model = architecture()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002)
    loss = nn.SmoothL1Loss(beta=0.2)
    ds = torch.utils.data.TensorDataset(torch.from_numpy(x), torch.from_numpy(y - current))
    batches = torch.utils.data.DataLoader(ds, batch_size=256, shuffle=True)
    best_state, best_loss, best_epoch = None, float("inf"), 0
    for epoch in range(1, 31):
        model.train()
        for bx, target in batches:
            optimizer.zero_grad()
            loss(model(bx), target).backward()
            optimizer.step()
        model.eval()
        with torch.inference_mode():
            validation = loss(model(torch.from_numpy(vx)), torch.from_numpy(vy - vc)).item()
        if validation < best_loss:
            best_state = {key: value.clone() for key, value in model.state_dict().items()}
            best_loss, best_epoch = validation, epoch
        if epoch - best_epoch >= 6:
            break
    model.load_state_dict(best_state)
    return model, {"epoch": best_epoch, "loss": round(best_loss, 7)}


def train(csv_path, output, held_out):
    torch.set_num_threads(4)
    observations = daily_observations(csv_path)
    if len(held_out) < 2 or not held_out <= observations.keys():
        raise ValueError("Supply at least two gauge IDs present in the archive for independent testing.")
    groups = prepare_windows(observations, held_out)
    expected = ("training", "validation", "future_years", "held_out_gauges")
    if any(not groups[group] for group in expected):
        raise ValueError("Training, validation, future years and held-out gauges all need complete windows.")

    _, x, y, current = arrays(groups["training"])
    _, vx, vy, vc = arrays(groups["validation"])
    candidates = {
        name: fit_network(architecture, x, y, current, vx, vy, vc)
        for name, architecture in (("tcn", StreamflowTCN), ("gru", StreamflowGRU))
    }
    selected = min(candidates, key=lambda name: candidates[name][1]["loss"])

    linear = np.column_stack((np.ones(len(x)), x))
    ridge = np.linalg.solve(linear.T @ linear + np.diag([0] + [10] * HISTORY), linear.T @ (y - current))
    report = {
        "status": "research_only", "source": "USGS approved daily mean discharge (00060 / 00003)",
        "lead_days": list(LEADS), "context_days": HISTORY, "seed": 42,
        "validation": {name: stats for name, (_, stats) in candidates.items()},
        "selected_using_validation": selected,
        "training_through": "2022-12-31", "validation_year": 2023, "test_from": "2024-01-01",
        "held_out_station_ids": sorted(held_out),
        "approved_daily_records": {key: len(values) for key, values in observations.items()},
        "windows": {group: len(values) for group, values in groups.items()},
        "windows_by_station": {
            group: {station: sum(record[0] == station for record in values)
                    for station in sorted({record[0] for record in values})}
            for group, values in groups.items()
        },
    }
    for group in ("future_years", "held_out_gauges"):
        station, gx, gy, gc = arrays(groups[group])
        with torch.inference_mode():
            changes = {name: model(torch.from_numpy(gx)).numpy() for name, (model, _) in candidates.items()}
        ridge_changes = np.column_stack((np.ones(len(gx)), gx)) @ ridge
        report[group] = metrics(station, np.expm1(gy), {
            **{name: np.expm1(np.maximum(gc + delta, 0)) for name, delta in changes.items()},
            "ridge": np.expm1(np.maximum(gc + ridge_changes, 0)),
            "persistence": np.broadcast_to(np.expm1(gc), gy.shape),
        })
    output.mkdir(parents=True, exist_ok=True)
    for name, (model, _) in candidates.items():
        torch.save(model.state_dict(), output / f"observed_streamflow_{name}.pth")
    (output / "observed_streamflow_metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, help="Columns: station,date,discharge_m3s")
    parser.add_argument("output", type=Path)
    parser.add_argument("--hold-out", required=True, nargs="+")
    args = parser.parse_args()
    train(args.csv, args.output, set(args.hold_out))
