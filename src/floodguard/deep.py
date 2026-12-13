"""Experiment E4: an MLP and an LSTM at each forecast horizon.

Run `python -m floodguard.deep`. The split, purging, change target and metrics
are those of experiment E1 (floodguard.train_eval). Inputs and the target are
scaled with train block statistics. Each network is fitted on the train block,
stopped early and chosen on validation RMSE, and predicts the test block once
after every choice is made. Runs go to model_runs and forecasts as scenario E4,
and reports/results_e4.md is generated from the database, with a comparison
against the five E1 models on the rows all seven share.

The MLP reads the plus_era5 features of hourly_features. The LSTM reads the
last 48 hours ending at t from hourly_inputs.
"""

import argparse
import copy
import random
import time

import numpy as np
import pandas as pd
import torch
from torch import nn

from floodguard.config import PROJECT_ROOT, load_config
from floodguard.features import block_bounds, build_features, era5_cells, read_hourly_inputs
from floodguard.train_eval import (BLOCKS, LEVEL, TIME_FORMAT, block_metrics, block_times, change_target,
                                   high_water, peak_errors, read_features, split_rows, store_runs)

SCENARIO = "E4"
MODELS = ("mlp", "lstm")


def configure_torch(config):
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(config["deep"]["threads"])


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# ---------------------------------------------------------------------------
# Inputs


def sequence_channels(inputs, config):
    """Hourly LSTM channels on the index of inputs (hourly_inputs), unscaled.

    Soil moisture z-scores and the calendar terms come from features.build_features,
    so they use the same train block statistics as hourly_features.
    """
    features, _ = build_features(inputs, config)
    available = {
        "navan_level_m": inputs["navan_level_m"],
        "trim_level_m": inputs["trim_level_m"],
        "dunsany_rain_mm": inputs["dunsany_rain_mm"],
        # skipna=False: a missing cell makes the catchment hour missing
        "era5_mean_rain_mm": inputs[era5_cells(config, "precip_mm")].mean(axis=1, skipna=False),
    }
    for column in ("soil_0_7cm_z", "soil_7_28cm_z", "hour_sin", "hour_cos", "month_sin", "month_cos"):
        available[column] = features[column]
    return pd.DataFrame({name: available[name] for name in config["deep"]["lstm"]["channels"]}, index=inputs.index)


def complete_windows(channels, window):
    """True at t when every channel has a value in each of the hours t-window+1 .. t."""
    missing = channels.isna().any(axis=1).astype(float)
    return (missing.rolling(window, min_periods=window).max() == 0).to_numpy()


def train_stats(values, n, config):
    """Mean and std (ddof 0) of each column over the train block rows of an (n, k) array."""
    first, last = block_bounds(n, config["split_fractions"])["train"]
    # C order so the sums, and the result, do not depend on how the array is laid out
    part = np.ascontiguousarray(np.asarray(values, dtype=float)[first:last])
    mean, std = np.nanmean(part, axis=0), np.nanstd(part, axis=0)
    return mean, np.where(std > 0, std, 1.0)


def windows(array, positions, window):
    """(rows, window, channels) array; row r holds positions[r]-window+1 .. positions[r]."""
    view = np.lib.stride_tricks.sliding_window_view(array, window, axis=0)   # (n - window + 1, C, window)
    return np.ascontiguousarray(view[np.asarray(positions) - window + 1].transpose(0, 2, 1))


def prepare(name, frame, horizon, config, sequence=None):
    """Scaled arrays per block for one model and horizon, plus the row counts.

    sequence is (scaled channel array, complete mask) for the LSTM.
    """
    if name == "mlp":
        kept, counts = split_rows(frame, horizon, config)
    else:
        kept, counts = split_rows(frame, horizon, config, usable=sequence[1], label="incomplete_window")
    change = {block: change_target(frame.loc[kept[block]], horizon) for block in BLOCKS}
    change_mean, change_std = float(change["train"].mean()), float(change["train"].std(ddof=0))

    if name == "mlp":
        columns = list(config["features"]["sets"][config["deep"]["mlp"]["feature_set"]])
        train_x = frame.loc[kept["train"], columns].to_numpy(dtype=float)
        x_mean, x_std = train_x.mean(axis=0), train_x.std(axis=0)
        x_std = np.where(x_std > 0, x_std, 1.0)

    data = {}
    for block in BLOCKS:
        part = frame.loc[kept[block]]
        if name == "mlp":
            x = (part[columns].to_numpy(dtype=float) - x_mean) / x_std
        else:
            x = windows(sequence[0], frame.index.get_indexer(kept[block]), config["deep"]["lstm"]["window_h"])
        data[block] = {
            "index": kept[block],
            "x": np.asarray(x, dtype=np.float32),
            "z": ((change[block] - change_mean) / change_std).to_numpy(dtype=np.float32),
            "level": part[LEVEL],
            "y": part[f"navan_target_{horizon}h"],
        }
    scale = {"change_mean": change_mean, "change_std": change_std}
    return data, counts, scale


# ---------------------------------------------------------------------------
# Networks and training


class SequenceNet(nn.Module):
    """LSTM over the window with a linear head on the last hidden state."""

    def __init__(self, n_channels, hidden_size, layers):
        super().__init__()
        self.lstm = nn.LSTM(n_channels, hidden_size, num_layers=layers, batch_first=True)
        self.head = nn.Linear(hidden_size, 1)

    def forward(self, x):
        output, _ = self.lstm(x)
        return self.head(output[:, -1])


def build_network(name, hidden_size, n_inputs, config):
    if name == "mlp":
        settings = config["deep"]["mlp"]
        layers, width = [], n_inputs
        for _ in range(settings["hidden_layers"]):
            layers += [nn.Linear(width, hidden_size), nn.ReLU(), nn.Dropout(settings["dropout"])]
            width = hidden_size
        return nn.Sequential(*layers, nn.Linear(width, 1))
    return SequenceNet(n_inputs, hidden_size, config["deep"]["lstm"]["layers"])



def predict(model, x, batch):
    model.eval()
    out = []
    with torch.no_grad():
        for start in range(0, len(x), batch):
            out.append(model(torch.from_numpy(x[start:start + batch])).squeeze(1).numpy())
    return np.concatenate(out).astype(float) if out else np.zeros(0)


def to_level(z, part, scale):
    return part["level"].to_numpy() + z * scale["change_std"] + scale["change_mean"]


def fit(name, hidden_size, data, scale, config):
    """Train one network; early stopping on validation RMSE (m), best epoch restored.

    Returns (model, history, best_epoch, epochs_trained, seconds).
    """
    settings = config["deep"][name]
    seed = config["deep"]["seed"]
    set_seed(seed)
    started = time.perf_counter()
    train, validation = data["train"], data["validation"]
    model = build_network(name, hidden_size, train["x"].shape[-1], config)
    optimiser = torch.optim.Adam(model.parameters(), lr=settings["learning_rate"])
    loss_fn = torch.nn.MSELoss()
    x, z = torch.from_numpy(train["x"]), torch.from_numpy(train["z"])
    generator = torch.Generator().manual_seed(seed)
    y_val = validation["y"].to_numpy()

    history, best = [], (np.inf, 0, None)
    for epoch in range(1, settings["max_epochs"] + 1):
        model.train()
        order = torch.randperm(len(x), generator=generator)
        total = 0.0
        for start in range(0, len(x), settings["batch_size"]):
            batch = order[start:start + settings["batch_size"]]
            optimiser.zero_grad()
            loss = loss_fn(model(x[batch]).squeeze(1), z[batch])
            loss.backward()
            optimiser.step()
            total += loss.item() * len(batch)
        z_val = predict(model, validation["x"], config["deep"]["eval_batch"])
        val_rmse = float(np.sqrt(np.mean((to_level(z_val, validation, scale) - y_val) ** 2)))
        history.append({"epoch": epoch, "train_loss": total / len(x),
                        "val_loss": float(np.mean((z_val - validation["z"]) ** 2)), "val_rmse": val_rmse})
        if val_rmse < best[0]:
            best = (val_rmse, epoch, copy.deepcopy(model.state_dict()))
        elif epoch - best[1] >= settings["patience"]:
            break
    model.load_state_dict(best[2])
    return model, history, best[1], len(history), time.perf_counter() - started


def choose(name, data, scale, config):
    """Fit each grid point on train and keep the lowest validation RMSE. Only train and validation reach here."""
    results, best = [], None
    for hidden_size in config["deep"][name]["grid"]["hidden_size"]:
        model, history, best_epoch, epochs, seconds = fit(name, hidden_size, data, scale, config)
        score = history[best_epoch - 1]["val_rmse"]
        results.append({"params": {"hidden_size": hidden_size}, "validation_rmse": score, "best_epoch": best_epoch,
                        "epochs_trained": epochs, "train_seconds": seconds})
        if best is None or score < best[0]:
            best = (score, hidden_size, model, history, best_epoch, epochs, seconds)
    return best[1:], results


# ---------------------------------------------------------------------------
# Experiment


def run_experiment(frame, inputs, config):
    """Both networks at every horizon, in memory. Returns (runs, context)."""
    configure_torch(config)
    if not frame.index.equals(inputs.index):
        raise RuntimeError("hourly_features and hourly_inputs are not on the same grid")
    found = high_water(frame, config)
    threshold = found["threshold_m"]
    test_first, test_last = block_times(frame.index, config)["test"]
    peaks = [p for p in pd.to_datetime(found["events"]).tz_localize("UTC") if test_first <= p <= test_last]

    window = config["deep"]["lstm"]["window_h"]
    channels = sequence_channels(inputs, config)
    channel_mean, channel_std = train_stats(channels.to_numpy(), len(channels), config)
    sequence = (((channels.to_numpy() - channel_mean) / channel_std).astype(np.float32),
                complete_windows(channels, window))

    runs, counts = [], []
    for horizon in config["evaluation"]["horizons_h"]:
        for name in MODELS:
            data, horizon_counts, scale = prepare(name, frame, horizon, config, sequence)
            counts += [dict(row, model=name) for row in horizon_counts]
            (hidden_size, model, history, best_epoch, epochs, seconds), grid_results = choose(name, data, scale, config)
            # the test block is predicted here, once, after the choice above
            predictions, metrics = {}, {}
            for block in ("validation", "test"):
                part = data[block]
                y_pred = to_level(predict(model, part["x"], config["deep"]["eval_batch"]), part, scale)
                predictions[block] = pd.DataFrame({"y_true": part["y"].to_numpy(), "y_pred": y_pred},
                                                  index=part["index"])
                metrics[block] = block_metrics(part["y"], y_pred, part["level"], threshold)
            metrics["test"]["events"] = peak_errors(data["test"]["index"], predictions["test"]["y_pred"], horizon,
                                                    frame[LEVEL], peaks, config["models"]["peak_window_h"])
            metrics["history"] = history
            metrics["best_epoch"] = best_epoch
            metrics["epochs_trained"] = epochs
            metrics["train_seconds"] = seconds
            runs.append({"model": name, "horizon_h": horizon, "chosen": {"hidden_size": hidden_size},
                         "grid_results": grid_results, "architecture": str(model), "scale": scale,
                         "metrics": metrics, "predictions": predictions,
                         "rows": horizon_counts})

    context = {
        "threshold_m": threshold,
        "blocks": {block: [first.strftime(TIME_FORMAT), last.strftime(TIME_FORMAT)]
                   for block, (first, last) in block_times(frame.index, config).items()},
        "channel_stats": {name: {"mean": float(m), "std": float(s)}
                          for name, m, s in zip(channels.columns, channel_mean, channel_std)},
        "counts": counts,
    }
    return runs, context


def records(runs, context, config):
    """model_runs and forecasts content for store_runs."""
    out = []
    for run in runs:
        name = run["model"]
        settings = {key: value for key, value in config["deep"][name].items() if key != "grid"}
        payload = {
            "chosen_params": run["chosen"],
            "grid": config["deep"][name]["grid"],
            "grid_results": run["grid_results"],
            "settings": settings,
            "architecture": run["architecture"],
            "seed": config["deep"]["seed"],
            "threads": config["deep"]["threads"],
            "target": f"navan_target_{run['horizon_h']}h - {LEVEL}",
            "target_scale": run["scale"],
            "blocks": context["blocks"],
            "split_fractions": config["split_fractions"],
            "rows": run["rows"],
            "high_water_threshold_m": context["threshold_m"],
        }
        if name == "mlp":
            payload["features"] = list(config["features"]["sets"][settings["feature_set"]])
            feature_set = settings["feature_set"]
        else:
            payload["channel_stats"] = context["channel_stats"]
            feature_set = f"sequence_{settings['window_h']}h"
        out.append({"model": name, "horizon_h": run["horizon_h"], "feature_set": feature_set, "config": payload,
                    "metrics": run["metrics"], "predictions": run["predictions"]})
    return out


def main():
    argparse.ArgumentParser(description="Run experiment E4 and write reports/results_e4.md.").parse_args()
    from floodguard import deep_report

    config = load_config()
    started = time.perf_counter()
    frame = read_features(config)
    inputs = read_hourly_inputs(config)
    runs, context = run_experiment(frame, inputs, config)
    store_runs(SCENARIO, records(runs, context, config), config)
    report = deep_report.write(config)
    print(f"scenario {SCENARIO}: {len(runs)} runs")
    print(f"{'model':<6}{'h':>3}{'hidden':>8}{'best epoch':>12}{'epochs':>8}{'fit s':>8}{'val RMSE':>10}{'test RMSE':>11}")
    for run in runs:
        m = run["metrics"]
        print(f"{run['model']:<6}{run['horizon_h']:>3}{run['chosen']['hidden_size']:>8}{m['best_epoch']:>12}"
              f"{m['epochs_trained']:>8}{m['train_seconds']:>8.0f}{m['validation']['rmse']:>10.4f}"
              f"{m['test']['rmse']:>11.4f}")
    print(f"wrote {report.relative_to(PROJECT_ROOT)}, {time.perf_counter() - started:.0f} s")


if __name__ == "__main__":
    main()
