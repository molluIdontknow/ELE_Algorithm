"""Run external CSV inference from a trained SOH MLP checkpoint (no retraining).

Example:
    python predict_external.py --csv external_test.csv --model soh_mlp_fp32.pt --int8 soh_mlp_int8.npz

Omit --int8 if only FP32 is needed. Use only trusted checkpoint files.
"""
import argparse
import warnings

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler


class SOHMLP(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, 16),
            nn.ReLU(),
            nn.Linear(16, 8),
            nn.ReLU(),
            nn.Linear(8, 1)
        )

    def forward(self, x):
        return self.network(x)


QMAX = 127
I32 = np.iinfo(np.int32)


def quantize_int8(values, scale):
    return np.clip(np.rint(values / scale), -QMAX, QMAX).astype(np.int8)


def requantize_relu(acc, multiplier, shift):
    product = np.maximum(acc.astype(np.int64), 0) * np.int64(multiplier)
    if shift > 0:
        product = (product + (1 << (shift - 1))) >> shift
    return np.clip(product, 0, QMAX).astype(np.int8)


def predict_int8(X_scaled, input_scale, params):
    """Match the integer inference reference in the training notebook."""
    activation_q = quantize_int8(X_scaled, input_scale)
    for i, layer in enumerate(params):
        acc = (
            activation_q.astype(np.int64) @ layer["weight"].astype(np.int64).T
            + layer["bias"].astype(np.int64)
        )
        if np.any(acc < I32.min) or np.any(acc > I32.max):
            raise OverflowError(f"Layer {i+1}: accumulator exceeds INT32.")
        acc = acc.astype(np.int32)
        if i < len(params) - 1:
            activation_q = requantize_relu(acc, layer["multiplier"], layer["shift"])
        else:
            return (acc.astype(np.float64) * (
                layer["input_scale"] * layer["weight_scale"]
            )).astype(np.float32).reshape(-1)


def load_quantized(npz_path, checkpoint):
    with np.load(npz_path, allow_pickle=False) as data:
        if str(data["model_id"].item()) != checkpoint["model_id"]:
            raise ValueError("FP32 and INT8 files are from different training runs.")
        if list(data["features"]) != list(checkpoint["features"]):
            raise ValueError("FP32/INT8 feature order differs.")
        if not np.array_equal(data["scaler_mean"], checkpoint["scaler_mean"]) or not np.array_equal(
                data["scaler_scale"], checkpoint["scaler_scale"]):
            raise ValueError("FP32 and INT8 preprocessing differs.")
        first_scale = float(data["input_scale"].item())
        layer_count = int(data["num_layers"].item())
        if layer_count != 3:
            raise ValueError("Expected 3 linear layers.")
        params = []
        for i in range(1, layer_count + 1):
            prefix = f"layer{i}_"
            layer = {
                "weight": data[prefix + "weight"].copy(),
                "bias": data[prefix + "bias"].copy(),
                "input_scale": float(data[prefix + "input_scale"].item()),
                "weight_scale": float(data[prefix + "weight_scale"].item()),
            }
            if i < layer_count:
                layer["multiplier"] = int(data[prefix + "multiplier"].item())
                layer["shift"] = int(data[prefix + "shift"].item())
            params.append(layer)
    return first_scale, params


def standardize(X, mean, scale):
    # Restore the fitted training scaler without fitting on external data.
    scaler = StandardScaler()
    scaler.mean_ = np.asarray(mean, dtype=np.float64)
    scaler.scale_ = np.asarray(scale, dtype=np.float64)
    scaler.n_features_in_ = len(scaler.mean_)
    return scaler.transform(np.asarray(X, dtype=np.float32))


def report_metrics(y, pred, label):
    mask = np.isfinite(y)
    if not mask.any():
        print(f"{label}: no ground-truth labels; metrics skipped.")
        return
    err = pred[mask] - y[mask]
    print(f"{label} vs provided labels (n={mask.sum()}): "
          f"MAE={np.mean(np.abs(err)):.6f}, MSE={np.mean(err**2):.6f}")
    denom = np.sum((y[mask] - np.mean(y[mask]))**2)
    if mask.sum() >= 2 and denom > 0:
        print(f"  R²={1 - np.sum(err**2)/denom:.6f}")
    else:
        print("  R² not defined for one sample or constant labels.")
    nonzero = y[mask] != 0
    if nonzero.any():
        print(f"  MAPE={np.mean(np.abs(err[nonzero] / y[mask][nonzero]))*100:.6f}%")
    print("  Confirm the SOH reference capacity before interpreting these metrics.")


def predict_external(csv_path, model_path, int8_path=None, output_path="external_predictions.csv"):
    checkpoint = torch.load(model_path, map_location="cpu", weights_only=True)
    if checkpoint.get("format_version") != 1 or checkpoint.get("architecture") != "SOHMLP_16_8":
        raise ValueError("Unsupported checkpoint format.")

    features = list(checkpoint["features"])
    target = checkpoint["target"]
    df = pd.read_csv(csv_path, dtype={"cell_global_id": str})
    if df.empty:
        raise ValueError("External CSV contains no rows.")
    absent = [f for f in features if f not in df]
    if absent:
        raise ValueError(f"Missing required features: {absent}")
    # Exact training feature order; never take the ground-truth target as input.
    X = df[features].apply(pd.to_numeric, errors="raise").to_numpy(dtype=np.float32)
    if not np.isfinite(X).all():
        raise ValueError("External features contain missing or non-finite values.")

    if "cell_global_id" in df:
        overlap = set(df["cell_global_id"].dropna()) & set(checkpoint["training_cell_ids"])
        if overlap:
            warnings.warn(f"External IDs overlap with training IDs: {sorted(overlap)}",
                          stacklevel=2)

    # Range checks are diagnostics, not a confidence interval or error estimate.
    lower = np.asarray(checkpoint["train_feature_min"], dtype=np.float32)
    upper = np.asarray(checkpoint["train_feature_max"], dtype=np.float32)
    out_of_range = (X < lower) | (X > upper)
    bad_features = [", ".join(np.asarray(features)[row]) for row in out_of_range]
    for j, f in enumerate(features):
        affected = out_of_range[:, j]
        if affected.any():
            warnings.warn(f"{f}: {affected.sum()} row(s) outside training range "
                          f"[{lower[j]:.6g}, {upper[j]:.6g}], external values "
                          f"[{X[affected,j].min():.6g}, {X[affected,j].max():.6g}].",
                          stacklevel=2)

    X_scaled = standardize(X, checkpoint["scaler_mean"], checkpoint["scaler_scale"])
    model = SOHMLP(len(features))
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.eval()
    with torch.inference_mode():
        fp32 = model(torch.from_numpy(X_scaled)).numpy().reshape(-1)

    output = df.copy()
    output["fp32_soh_pct"] = fp32
    output["outside_train_range"] = out_of_range.any(axis=1)
    output["outside_train_features"] = bad_features
    predictions = {"FP32": fp32}
    if int8_path:
        first_scale, params = load_quantized(int8_path, checkpoint)
        # Flag inputs requiring clipping in the INT8 calibration range.
        clipped = np.abs(np.rint(X_scaled / first_scale)) > QMAX
        output["int8_input_clipped"] = clipped.any(axis=1)
        output["int8_clipped_features"] = [
            ", ".join(np.asarray(features)[row]) for row in clipped
        ]
        if clipped.any():
            warnings.warn("INT8 input saturation detected: prediction may be unreliable.", stacklevel=2)
        int8 = predict_int8(X_scaled, first_scale, params)
        output["int8_soh_pct"] = int8
        output["fp32_int8_abs_difference"] = np.abs(fp32 - int8)
        predictions["INT8"] = int8
    # Intentionally do not clamp SOH into a plausible range: expose extrapolation.
    if target in df:
        y = pd.to_numeric(df[target], errors="raise").to_numpy(dtype=float)
        for label, pred in predictions.items():
            report_metrics(y, pred, label)
    else:
        print("No SOH labels supplied; prediction only.")

    output.to_csv(output_path, index=False)
    print(output.to_string(index=False))
    print(f"Saved {output_path}")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", default="external_test.csv")
    parser.add_argument("--model", default="soh_mlp_fp32.pt")
    parser.add_argument("--int8", default=None, help="Optional INT8 .npz from the same training run.")
    parser.add_argument("--output", default="external_predictions.csv")
    args = parser.parse_args()
    predict_external(args.csv, args.model, args.int8, args.output)
