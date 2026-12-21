"""FPGA-oriented static INT8 PTQ, from a saved FP32 checkpoint."""
import math
import hashlib
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from predict_external import SOHMLP, standardize, predict_int8, quantize_int8, QMAX, I32

def get_scale(values):
    max_abs = float(np.max(np.abs(values)))
    if not np.isfinite(max_abs):
        raise ValueError("Non-finite calibration values.")
    return max_abs / QMAX if max_abs > 0 else 1.0

def quantize_bias_int32(bias, input_scale, weight_scale):
    q = np.rint(bias.astype(np.float64) / (input_scale * weight_scale))
    if not np.all(np.isfinite(q)) or np.any(q < I32.min) or np.any(q > I32.max):
        raise OverflowError("Quantized bias exceeds INT32 range.")
    return q.astype(np.int32)

def fixed_point_multiplier(real_multiplier):
    # real_multiplier ≈ multiplier / 2**shift
    mantissa, exponent = math.frexp(float(real_multiplier))
    multiplier = int(round(mantissa * (1 << 31)))
    if multiplier == (1 << 31):
        multiplier //= 2
        exponent += 1
    shift = 31 - exponent
    if not 0 <= shift <= 62:
        raise ValueError(f"Unsupported requantization shift: {shift}")
    return multiplier, shift

def calibrate_int8_mlp(model, X_calibration_scaled):
    model.eval()
    layers = [model.network[i] for i in (0, 2, 4)]
    params = []
    activation = np.asarray(X_calibration_scaled, dtype=np.float32)
    input_scale = get_scale(activation)
    first_scale = input_scale

    for i, layer in enumerate(layers):
        weight = layer.weight.detach().cpu().numpy().astype(np.float32)
        bias = layer.bias.detach().cpu().numpy().astype(np.float32)
        weight_scale = get_scale(weight)
        weight_q = quantize_int8(weight, weight_scale)
        bias_q = quantize_bias_int32(bias, input_scale, weight_scale)

        # Verify worst-case accumulator range, including bias.
        accumulation_bound = QMAX * np.sum(
            np.abs(weight_q.astype(np.int64)), axis=1
        ) + np.abs(bias_q.astype(np.int64))
        if np.any(accumulation_bound > I32.max):
            raise OverflowError(f"INT32 accumulator overflow risk in layer {i+1}")

        layer_params = {
            "weight": weight_q,
            "bias": bias_q,
            "input_scale": input_scale,
            "weight_scale": weight_scale,
        }

        # Float forward pass for activation-range calibration on training data.
        activation = activation @ weight.T + bias
        if i < len(layers) - 1:
            activation = np.maximum(activation, 0)
            output_scale = get_scale(activation)
            multiplier, shift = fixed_point_multiplier(
                input_scale * weight_scale / output_scale
            )
            layer_params.update({
                "output_scale": output_scale,
                "multiplier": multiplier,
                "shift": shift
            })
            input_scale = output_scale

        params.append(layer_params)

    return first_scale, params

def load_quantization_data(csv_filename, checkpoint_path):
    """Use only the original training rows to calibrate and original test rows to evaluate."""
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if checkpoint.get("format_version") != 1 or checkpoint.get("architecture") != "SOHMLP_16_8":
        raise ValueError("Unsupported FP32 checkpoint.")
    expected = checkpoint.get("training_csv_sha256")
    if expected is not None:
        actual = hashlib.sha256(Path(csv_filename).read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError("CSV differs from the original training data. Use the original CSV.")
    else:
        warnings.warn("Legacy checkpoint has no CSV fingerprint. Use the exact original ELEcourse.csv.", stacklevel=2)

    df = pd.read_csv(csv_filename, dtype={"cell_global_id": str})
    features, target = list(checkpoint["features"]), checkpoint["target"]
    required = ["cell_global_id", *features, target]
    missing = [name for name in required if name not in df]
    if missing:
        raise ValueError(f"CSV missing columns: {missing}")
    ids = df["cell_global_id"]
    train_ids = set(checkpoint["training_cell_ids"])
    val_ids = set(checkpoint["validation_cell_ids"])
    test_ids = set(checkpoint["internal_test_cell_ids"])
    if train_ids & val_ids or train_ids & test_ids or val_ids & test_ids:
        raise ValueError("Checkpoint splits overlap.")
    if ids.isna().any() or set(ids) != train_ids | val_ids | test_ids:
        raise ValueError("CSV battery IDs differ from original checkpoint splits.")
    train = df.loc[ids.isin(train_ids)].copy()
    test = df.loc[ids.isin(test_ids)].copy()
    X_train, X_test = (part[features].apply(pd.to_numeric, errors="raise").to_numpy(dtype=np.float32)
                       for part in (train, test))
    y_test = pd.to_numeric(test[target], errors="raise").to_numpy(dtype=np.float32)
    if not all(np.isfinite(a).all() for a in (X_train, X_test, y_test)):
        raise ValueError("Calibration/internal test contains invalid values.")

    model = SOHMLP(len(features))
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.eval()

    mean, scale = checkpoint["scaler_mean"], checkpoint["scaler_scale"]
    X_train_scaled = standardize(X_train, mean, scale)
    X_test_scaled = standardize(X_test, mean, scale)
    with torch.inference_mode():
        fp32 = model(torch.from_numpy(X_test_scaled)).numpy().reshape(-1)
    print(f"Calibration: {len(train)} rows (training only); internal test: {len(test)} rows")
    return {
        "checkpoint": checkpoint, "model": model, "X_train_scaled": X_train_scaled,
        "X_test_scaled": X_test_scaled, "y_test": y_test, "fp32": fp32,
        "test_ids": test["cell_global_id"].to_numpy(),
    }

def quantize(data):
    input_scale, params = calibrate_int8_mlp(data["model"], data["X_train_scaled"])
    prediction = predict_int8(data["X_test_scaled"], input_scale, params)
    return {"input_scale": input_scale, "params": params, "prediction": prediction}

def performance(y_true, prediction):
    nonzero = y_true != 0
    mape = (np.mean(np.abs((y_true[nonzero] - prediction[nonzero]) /
                           y_true[nonzero])) * 100) if np.any(nonzero) else np.nan
    return {
        "MSE": mean_squared_error(y_true, prediction),
        "MAE": mean_absolute_error(y_true, prediction),
        "R²": r2_score(y_true, prediction),
        "MAPE (%)": mape
    }

def compare_models(data, quantized):
    y_test, test_prediction = data["y_test"], data["fp32"]
    int8_prediction = quantized["prediction"]
    model, int8_params = data["model"], quantized["params"]
    comparison = pd.DataFrame({
        "FP32": performance(y_test, test_prediction),
        "INT8 PTQ": performance(y_test, int8_prediction)
    }).T
    print(comparison.round(6))
    print(f"Mean absolute FP32–INT8 prediction difference: "
          f"{np.mean(np.abs(test_prediction - int8_prediction)):.6f} SOH points")

    float_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    int8_bytes = sum(l["weight"].nbytes + l["bias"].nbytes for l in int8_params)
    print(f"FP32 weights + biases: {float_bytes} bytes")
    print(f"INT8 weights + INT32 biases: {int8_bytes} bytes")
    print(f"Parameter compression (excluding scales and metadata): {float_bytes / int8_bytes:.2f}x")

    lo = min(y_test.min(), test_prediction.min(), int8_prediction.min())
    hi = max(y_test.max(), test_prediction.max(), int8_prediction.max())
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(y_test, test_prediction, s=20, alpha=0.65, label="FP32")
    ax.scatter(y_test, int8_prediction, s=20, alpha=0.65, label="INT8 PTQ")
    ax.plot([lo, hi], [lo, hi], "--", color="gray")
    ax.set_xlabel("Actual SOH (%)")
    ax.set_ylabel("Predicted SOH (%)")
    ax.set_title("FP32 vs INT8 on held-out batteries")
    ax.legend()
    ax.grid(alpha=0.2)
    plt.tight_layout()
    plt.show()

    return comparison

def export_int8(data, quantized, path, predictions_path="soh_test_predictions.csv"):
    checkpoint = data["checkpoint"]
    export = {
        "model_id": np.asarray(checkpoint["model_id"]),
        "features": np.asarray(checkpoint["features"], dtype=str),
        "target": np.asarray(checkpoint["target"]),
        "scaler_mean": np.asarray(checkpoint["scaler_mean"]),
        "scaler_scale": np.asarray(checkpoint["scaler_scale"]),
        "input_scale": np.float64(quantized["input_scale"]),
        "num_layers": np.int32(len(quantized["params"])),
    }
    for i, layer in enumerate(quantized["params"]):
        for key, value in layer.items():
            export[f"layer{i+1}_{key}"] = np.asarray(value)
    np.savez(path, **export)
    print(f"Saved {path}")

    # Same test vectors and feature order used by the FPGA reference.
    test_vectors = pd.DataFrame({
        "cell_global_id": data["test_ids"],
        "actual_soh": data["y_test"],
        "fp32_soh": data["fp32"],
        "int8_soh": quantized["prediction"],
    })
    X_test_q = quantize_int8(data["X_test_scaled"], quantized["input_scale"])
    for j, feature in enumerate(checkpoint["features"]):
        test_vectors[f"input_int8_{feature}"] = X_test_q[:, j]
    test_vectors.to_csv(predictions_path, index=False)
    print(f"Saved {predictions_path}")
