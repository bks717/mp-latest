"""Train an offline local/upstream discharge model and hold out the 2025 Skagit flood."""
import argparse
from datetime import date, timedelta
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

GAUGES = ("12200500", "12194000", "12189500")
LOOKBACK, LEADS = 14, 3


def windows(archive):
    dates = sorted(date.fromisoformat(value) for value in archive[GAUGES[0]])
    result = {"training": [], "validation": [], "test": []}
    look_back = timedelta(days=LOOKBACK - 1)
    for issue in dates:
        first, end = issue - look_back, issue + timedelta(days=LEADS)
        if end.year <= 2022:
            split = "training"
        elif first.year == 2023 and end.year == 2023:
            split = "validation"
        elif first.year >= 2024:
            split = "test"
        else:
            continue
        history = [[archive[station].get((first + timedelta(days=i)).isoformat(), np.nan)
                    for station in GAUGES] for i in range(LOOKBACK)]
        target = [archive[GAUGES[0]].get((issue + timedelta(days=i)).isoformat(), np.nan)
                  for i in range(1, LEADS + 1)]
        values = np.asarray(history + [target], dtype=np.float32)
        if np.isfinite(values).all() and (values >= 0).all():
            result[split].append((issue, values[:-1], values[-1]))
    return result


def arrays(rows, mean, scale):
    dates, histories, targets = zip(*rows)
    x = np.log1p(np.stack(histories))
    last = x[:, -1, 0:1]
    return dates, (x - mean) / scale, np.log1p(np.stack(targets)) - last, last


class SkagitGRU(nn.Module):
    def __init__(self):
        super().__init__()
        self.gru = nn.GRU(len(GAUGES), 16, batch_first=True)
        self.head = nn.Linear(16, LEADS)

    def forward(self, history):
        _, hidden = self.gru(history)
        return self.head(hidden[-1])


def train(archive, output):
    torch.manual_seed(42)
    torch.set_num_threads(4)
    splits = windows(archive)
    if min(map(len, splits.values())) < 100:
        raise ValueError("Not enough approved contiguous gauge windows in one or more splits.")
    logged = np.log1p(np.stack([history for _, history, _ in splits["training"]]))
    mean, scale = logged.mean((0, 1)), logged.std((0, 1))
    _, x, y, _ = arrays(splits["training"], mean, scale)
    _, vx, vy, _ = arrays(splits["validation"], mean, scale)
    model = SkagitGRU()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002)
    loss = nn.SmoothL1Loss(beta=.10)
    best = float("inf")
    batches = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(torch.from_numpy(x), torch.from_numpy(y)), batch_size=128, shuffle=True,
    )
    for epoch in range(1, 31):
        model.train()
        for bx, by in batches:
            optimizer.zero_grad()
            loss(model(bx), by).backward()
            optimizer.step()
        model.eval()
        with torch.inference_mode():
            score = loss(model(torch.from_numpy(vx)), torch.from_numpy(vy)).item()
        if score < best:
            best, best_epoch = score, epoch
            state = {key: value.clone() for key, value in model.state_dict().items()}
        if epoch - best_epoch >= 6:
            break
    model.load_state_dict(state)
    features = np.column_stack([np.ones(len(x)), x.reshape(len(x), -1)])
    ridge = np.linalg.solve(features.T @ features + np.eye(features.shape[1]) * 10, features.T @ y)
    dates, tx, ty, current = arrays(splits["test"], mean, scale)
    with torch.inference_mode():
        neural = model(torch.from_numpy(tx)).numpy()
    linear = np.column_stack([np.ones(len(tx)), tx.reshape(len(tx), -1)]) @ ridge
    actual = np.expm1(ty + current)
    predictions = {"gru": neural, "ridge": linear, "persistence": np.zeros_like(ty)}
    forecasts = {name: np.expm1(np.maximum(values + current, 0)) for name, values in predictions.items()}
    results = {"gauges": GAUGES, "windows": {k: len(v) for k, v in splits.items()},
               "best_epoch": best_epoch, "validation_loss": best, "deployment": "research_only",
               "held_out_metrics": {}, "event_checks": {}}
    for name, values in forecasts.items():
        error = np.abs(values - actual)
        threshold = np.quantile(actual, .9, axis=0)
        results["held_out_metrics"][name] = {
            "mae_m3s": error.mean(axis=0).tolist(),
            "high_flow_mae_m3s": [float(error[actual[:, i] >= threshold[i], i].mean()) for i in range(LEADS)],
        }
    for issue in ("2025-12-07", "2025-12-09"):
        day = date.fromisoformat(issue)
        if day in dates:
            index = dates.index(day)
            results["event_checks"][issue] = {"observed": actual[index].tolist(),
                                               **{name: values[index].tolist() for name, values in forecasts.items()}}
    torch.save({"weights": state, "means": mean.tolist(), "scales": scale.tolist()}, output / "skagit_research_gru.pth")
    (output / "skagit_discharge_benchmark.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    train(json.loads(args.archive.read_text(encoding="utf-8-sig")), args.output)
