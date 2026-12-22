"""High-level SOH workflows for notebooks 02 and 03.

Uses the existing soh_quantization.py, predict_external.py, and (for firmware
ZIP conversion only) convert_external_features.py. No external-data fitting.
"""
from pathlib import Path
from contextlib import redirect_stdout
from tempfile import TemporaryDirectory
import io
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
from IPython.display import display

from soh_quantization import (
    load_quantization_data, quantize, export_int8, performance,
    quantize_bias_int32, fixed_point_multiplier,
)
from predict_external import load_quantized, predict_int8, predict_external, standardize, QMAX, I32


def make_wrs(data, baseline, factor):
    # Deep-copy all layer parameters; keep baseline weights and hidden ranges.
    params = [
        {key: value.copy() if isinstance(value, np.ndarray) else value
         for key, value in layer.items()}
        for layer in baseline["params"]
    ]
    first = params[0]
    input_scale = float(baseline["input_scale"]) * float(factor)
    if not np.isfinite(input_scale) or input_scale <= 0:
        raise ValueError("Invalid widened input scale.")

    # Recompute from original FP32 bias, not already-rounded INT32 bias.
    fp32_bias = data["model"].network[0].bias.detach().cpu().numpy()
    first["input_scale"] = input_scale
    first["bias"] = quantize_bias_int32(
        fp32_bias, input_scale, first["weight_scale"]
    )
    first["multiplier"], first["shift"] = fixed_point_multiplier(
        input_scale * first["weight_scale"] / first["output_scale"]
    )

    # Check all integer accumulator and intermediate requantization bounds.
    for i, layer in enumerate(params):
        bound = QMAX * np.abs(layer["weight"].astype(np.int64)).sum(axis=1)
        bound += np.abs(layer["bias"].astype(np.int64))
        if np.any(bound > I32.max):
            raise OverflowError(f"Layer {i+1}: INT32 accumulator overflow risk.")
        if "multiplier" in layer:
            shift = int(layer["shift"])
            rounding = (1 << (shift - 1)) if shift else 0
            if int(bound.max()) * int(layer["multiplier"]) + rounding > np.iinfo(np.int64).max:
                raise OverflowError(f"Layer {i+1}: INT64 requantization overflow risk.")

    return {
        "input_scale": input_scale,
        "params": params,
        "prediction": predict_int8(data["X_test_scaled"], input_scale, params),
    }


def hidden_saturation(X_scaled, input_scale, params):
    q = np.clip(np.rint(X_scaled / input_scale), -QMAX, QMAX).astype(np.int8)
    flags = []
    for layer in params[:-1]:
        acc = q.astype(np.int64) @ layer["weight"].astype(np.int64).T
        acc += layer["bias"].astype(np.int64)
        if np.any(acc < I32.min) or np.any(acc > I32.max):
            raise OverflowError("Hidden layer accumulator exceeds INT32.")
        raw = np.maximum(acc, 0) * np.int64(layer["multiplier"])
        shift = layer["shift"]
        if shift:
            raw = (raw + (1 << (shift - 1))) >> shift
        flags.append((raw > QMAX).any(axis=1))
        q = np.clip(raw, 0, QMAX).astype(np.int8)
    return np.column_stack(flags).any(axis=1)


def run_quantization(train_csv="ELEcourse.csv", fp32_model="soh_mlp_fp32.pt",
                     int8_model="soh_mlp_int8.npz", wrs_model="soh_mlp_int8_wrs.npz",
                     wrs_factor=2.2):
    """Produce matching INT8 + WRS artifacts and display held-out test metrics."""
    for path in (train_csv, fp32_model):
        if not Path(path).is_file():
            raise FileNotFoundError(f"Missing {path}. Upload the original CSV and the model from 01.")
    if not np.isfinite(wrs_factor) or wrs_factor < 1:
        raise ValueError("wrs_factor must be finite and >= 1.")
    if Path(int8_model).resolve() == Path(wrs_model).resolve():
        raise ValueError("Use different filenames for INT8 and WRS.")


    data = load_quantization_data(train_csv, fp32_model)
    baseline = quantize(data)


    wrs = make_wrs(data, baseline, wrs_factor)

    export_int8(data, baseline, int8_model, predictions_path="soh_test_predictions.csv")
    export_int8(data, wrs, wrs_model, predictions_path="soh_test_predictions_wrs.csv")

    # Store the experimental factor without changing existing NPZ field names.
    with np.load(wrs_model, allow_pickle=False) as saved:
        wrs_export = {key: saved[key].copy() for key in saved.files}
    wrs_export["wrs_factor"] = np.float64(wrs_factor)
    np.savez(wrs_model, **wrs_export)

    # Reload from disk using the same validation and inference code as 03.
    # This checks model ID, feature order, and scaler compatibility.
    predictions = {"FP32": data["fp32"]}
    for name, path, expected in [
        ("INT8 PTQ", int8_model, baseline),
        ("WRS PTQ", wrs_model, wrs),
    ]:
        scale, params = load_quantized(path, data["checkpoint"])
        pred = predict_int8(data["X_test_scaled"], scale, params)
        np.testing.assert_array_equal(pred, expected["prediction"])
        predictions[name] = pred

    print("Verified: both INT8 models match FP32 model_id =", data["checkpoint"]["model_id"])


    y = data["y_test"]
    X_test = data["X_test_scaled"]
    summary = pd.DataFrame({
        name: performance(y, pred) for name, pred in predictions.items()
    }).T
    summary["Input clipped rows"] = [
        0,
        int((np.abs(np.rint(X_test / baseline["input_scale"])) > QMAX).any(axis=1).sum()),
        int((np.abs(np.rint(X_test / wrs["input_scale"])) > QMAX).any(axis=1).sum()),
    ]
    summary["Input scale"] = [np.nan, baseline["input_scale"], wrs["input_scale"]]
    summary.to_csv("internal_quantization_comparison.csv")
    display(summary.round(6))

    fp32_bytes = sum(p.numel() * p.element_size() for p in data["model"].parameters())
    int8_bytes = sum(l["weight"].nbytes + l["bias"].nbytes for l in baseline["params"])
    print(f"Weight + bias storage: FP32 {fp32_bytes} B, INT8/WRS {int8_bytes} B "
          f"({fp32_bytes/int8_bytes:.2f}x; excluding scales and metadata).")


    fig, ax = plt.subplots(figsize=(6, 5))
    for name, pred in predictions.items():
        ax.scatter(y, pred, s=22, alpha=0.65, label=name)
    lo = min(y.min(), *(p.min() for p in predictions.values()))
    hi = max(y.max(), *(p.max() for p in predictions.values()))
    ax.plot([lo, hi], [lo, hi], "--", color="gray", label="Ideal")
    ax.set(xlabel="Actual SOH (%)", ylabel="Estimated SOH (%)", title="Internal test")
    ax.grid(alpha=0.2)
    ax.legend()
    fig.tight_layout()
    fig.savefig("internal_quantization_comparison.png", dpi=180)
    plt.show()


    return summary


def external_error_summary(results, target, pred_columns):
    """Return per-model absolute error extremes; store per-row errors in %p."""
    label = (pd.to_numeric(results[target], errors="raise").to_numpy(float)
             if target in results else np.full(len(results), np.nan))
    mask = np.isfinite(label)
    labeled_positions = np.flatnonzero(mask)
    summary = {}
    for name, col in pred_columns.items():
        pred = results[col].to_numpy(float)
        if not np.isfinite(pred[mask]).all():
            raise ValueError(f"{name}: non-finite SOH estimate for a labeled row.")
        abs_err = np.abs(pred[mask] - label[mask])
        per_row = np.full(len(results), np.nan)
        per_row[mask] = abs_err
        results[col.replace("_soh_pct", "_abs_error_pp")] = per_row
        worst_cell = None
        if abs_err.size and "cell_global_id" in results:
            # On a tie, report the first worst row in CSV order.
            worst_cell = results["cell_global_id"].iloc[
                labeled_positions[int(abs_err.argmax())]
            ]
        summary[name] = {
            "Labeled rows": int(mask.sum()),
            "Max |error| (pp)": float(abs_err.max()) if abs_err.size else np.nan,
            "Min |error| (pp)": float(abs_err.min()) if abs_err.size else np.nan,
            "Worst cell": worst_cell,
        }
    return pd.DataFrame.from_dict(summary, orient="index")


def run_external_validation(csv_path, fp32_model="soh_mlp_fp32.pt",
                            int8_model="soh_mlp_int8.npz", wrs_model="soh_mlp_int8_wrs.npz",
                            convert_firmware_zip=False,
                            firmware_zip="SOH_features_cellC_RPT1.zip", basis="cell",
                            output_csv="external_validation_comparison.csv",
                            metrics_csv="external_validation_metrics.csv"):
    """Validate saved models; return per-row results and absolute error extrema."""
    for path in (fp32_model, int8_model, wrs_model):
        if not Path(path).is_file():
            raise FileNotFoundError(f"Missing {path}. Transfer all three model files from 01/02.")

    checkpoint = torch.load(fp32_model, map_location="cpu", weights_only=True)
    loaded = {}
    for name, path in [("INT8 PTQ", int8_model), ("WRS PTQ", wrs_model)]:
        try:
            loaded[name] = load_quantized(path, checkpoint)
        except ValueError as exc:
            raise ValueError(
                f"{name}: {path} is incompatible with {fp32_model}. "
                "Run all cells in 02 using this exact FP32 checkpoint, then transfer both new NPZ files. "
                f"Details: {exc}"
            ) from exc

    # Detect an accidentally duplicated baseline file or stale non-WRS file.
    with np.load(wrs_model, allow_pickle=False) as saved:
        if "wrs_factor" not in saved.files:
            raise ValueError("WRS metadata missing. Regenerate WRS using the revised 02.")
        factor = float(saved["wrs_factor"].item())
    if not np.isfinite(factor) or factor < 1 or not np.isclose(
        loaded["WRS PTQ"][0], loaded["INT8 PTQ"][0] * factor, rtol=1e-10, atol=0
    ):
        raise ValueError("WRS scale does not match baseline and saved factor. Rerun 02.")

    print(f"Model compatibility: OK | WRS factor: {factor:g}")


    if convert_firmware_zip:
        from convert_external_features import convert_zip
        external = convert_zip(firmware_zip, basis=basis)
        external.to_csv(csv_path, index=False)
    elif not Path(csv_path).is_file():
        raise FileNotFoundError(f"Missing {csv_path}. Set the exact CSV filename or enable convert_firmware_zip.")

    external = pd.read_csv(csv_path, dtype={"cell_global_id": str})
    if external.empty:
        raise ValueError("External CSV contains no rows.")


    # Reuse the existing predictor with no change to its model ID checks.
    # Capture expected diagnostic warnings (reported in the final table).
    # Unexpected warnings still appear normally.
    def quiet_validation(path, output_path):
        with warnings.catch_warnings(record=True) as recorded, redirect_stdout(io.StringIO()):
            warnings.simplefilter("always")
            result = predict_external(
                csv_path=csv_path,
                model_path=fp32_model,
                int8_path=path,
                output_path=output_path,
            )
        for item in recorded:
            msg = str(item.message)
            if not (
                item.category is UserWarning and
                ("row(s) outside training range" in msg or
                 "INT8 input saturation detected" in msg or
                 "External IDs overlap with training IDs" in msg)
            ):
                warnings.warn(msg, item.category, stacklevel=2)
        return result

    with TemporaryDirectory() as tmp:
        int8_results = quiet_validation(int8_model, str(Path(tmp) / "int8.csv"))
        wrs_results = quiet_validation(wrs_model, str(Path(tmp) / "wrs.csv"))

    # Both passes must have used exactly the same data and FP32 estimates.
    np.testing.assert_array_equal(int8_results["fp32_soh_pct"], wrs_results["fp32_soh_pct"])
    results = int8_results.copy()
    results["wrs_soh_pct"] = wrs_results["int8_soh_pct"]
    results["wrs_input_clipped"] = wrs_results["int8_input_clipped"]
    results["wrs_clipped_features"] = wrs_results["int8_clipped_features"]
    results["fp32_wrs_abs_difference"] = np.abs(
        results["fp32_soh_pct"] - results["wrs_soh_pct"]
    )

    # Newly widened inputs may still saturate hidden layers.
    # Match predict_int8's integer rounding; report clipping before saturation.
    features = list(checkpoint["features"])
    X = results[features].to_numpy(dtype=np.float32)
    X_scaled = standardize(X, checkpoint["scaler_mean"], checkpoint["scaler_scale"])


    results["int8_hidden_clipped"] = hidden_saturation(X_scaled, *loaded["INT8 PTQ"])
    results["wrs_hidden_clipped"] = hidden_saturation(X_scaled, *loaded["WRS PTQ"])

    target = checkpoint["target"]
    pred_columns = {
        "FP32": "fp32_soh_pct",
        "INT8 PTQ": "int8_soh_pct",
        "WRS PTQ": "wrs_soh_pct",
    }

    # Keep all raw estimates, and flag extrapolation without artificially clamping SOH.
    for col in pred_columns.values():
        results[col.replace("_soh_pct", "_soh_outside_0_100")] = (
            (results[col] < 0) | (results[col] > 100)
        )
    metrics = external_error_summary(results, target, pred_columns)
    results.to_csv(output_csv, index=False)

    # Compact estimate table; absolute errors and full diagnostics are in the CSV.
    cols = ["cell_global_id", target, *pred_columns.values()]
    shown = results[[c for c in cols if c in results]].rename(columns={
        "cell_global_id": "Cell", target: "Actual (%)",
        "fp32_soh_pct": "FP32 (%)", "int8_soh_pct": "INT8 (%)",
        "wrs_soh_pct": "WRS (%)",
    })
    # float64 makes pandas decimal rounding visibly consistent for float32 outputs.
    for col in ["Actual (%)", "FP32 (%)", "INT8 (%)", "WRS (%)"]:
        if col in shown:
            shown[col] = pd.to_numeric(shown[col], errors="raise").astype(float).round(4)
    display(shown)

    metrics["Input clipped rows"] = [
        0, int(results["int8_input_clipped"].sum()), int(results["wrs_input_clipped"].sum())
    ]
    metrics["Hidden clipped rows"] = [
        0, int(results["int8_hidden_clipped"].sum()), int(results["wrs_hidden_clipped"].sum())
    ]
    metrics["SOH outside 0–100% rows"] = [
        int(results[col.replace("_soh_pct", "_soh_outside_0_100")].sum())
        for col in pred_columns.values()
    ]
    metrics.to_csv(metrics_csv)

    # Keep missing numeric errors as NaN in the dataframe/CSV, display N/A.
    metrics_view = metrics[[
        "Labeled rows", "Max |error| (pp)", "Min |error| (pp)", "Worst cell"
    ]].round(4)
    metrics_view = metrics_view.astype(object).where(metrics_view.notna(), "N/A")
    display(metrics_view)

    n_rows = len(results)
    n_labeled = int(metrics["Labeled rows"].iloc[0])
    info = f"Validation: {n_rows} rows | {n_labeled} labeled"
    if "cell_global_id" in results:
        cells = results["cell_global_id"].dropna()
        info += f" | {cells.nunique()} distinct cell IDs"
        overlap = set(cells) & set(checkpoint["training_cell_ids"])
        if overlap:
            print(f"WARNING: Training IDs overlap with external IDs: {sorted(overlap)}")
    print(info)
    if n_labeled == 0:
        print("No valid SOH labels: errors are N/A.")
    elif n_labeled == 1:
        print("One labeled row: maximum and minimum absolute errors are identical.")
    if "cell_global_id" in results and cells.nunique() < n_rows:
        print("Repeated rows of the same cell are not independent battery samples.")

    print(f"Outside training feature range: {int(results['outside_train_range'].sum())}/{n_rows} rows.")
    print(
        f"Input clipping (INT8 / WRS): {metrics.loc['INT8 PTQ', 'Input clipped rows']} / "
        f"{metrics.loc['WRS PTQ', 'Input clipped rows']} rows | "
        f"Hidden clipping: {metrics.loc['INT8 PTQ', 'Hidden clipped rows']} / "
        f"{metrics.loc['WRS PTQ', 'Hidden clipped rows']} rows."
    )
    outside_soh = {
        name: int(metrics.loc[name, "SOH outside 0–100% rows"])
        for name in pred_columns if metrics.loc[name, "SOH outside 0–100% rows"] > 0
    }
    if outside_soh:
        print("Raw estimates outside 0–100% (not clamped): " +
              ", ".join(f"{name} {count}/{n_rows}" for name, count in outside_soh.items()) +
              ". Check feature domain and SOH reference capacity.")
    elif n_labeled:
        print("Confirm the SOH reference capacity before interpreting errors.")
    print(f"Saved: {output_csv}, {metrics_csv}")

    return results, metrics
