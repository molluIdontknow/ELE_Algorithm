"""Training, grouped holdout, and diagnostic helpers for the SOH MLP."""
import copy
import hashlib
import random
import uuid
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from predict_external import SOHMLP

FEATURES = ["cc_mean_voltage_0p6A", "dcirohm", "soc50_3A_r1s", "deltat023840", "dt02d_4038"]
TARGET = "soh_label_pct"

@dataclass
class TrainingConfig:
    val_size: float = 0.15
    test_size: float = 0.15
    batch_size: int = 5
    max_epochs: int = 2000
    learning_rate: float = 0.001
    weight_decay: float = 1e-4
    scheduler_patience: int = 15
    scheduler_factor: float = 0.5
    min_lr: float = 1e-6
    early_stopping_patience: int = 60
    min_epochs: int = 100
    permutation_repeats: int = 30
    seed: int = 42

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def csv_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def prepare_data(csv_filename, config):
    """Create a single train/validation/test split by battery ID."""
    df = pd.read_csv(csv_filename)
    required = ["cell_global_id", *FEATURES, TARGET]
    missing = [name for name in required if name not in df.columns]
    if missing:
        raise ValueError(f"Training CSV missing columns: {missing}")
    groups = df["cell_global_id"]
    X_ALL = df[FEATURES].apply(pd.to_numeric, errors="raise").to_numpy(dtype=np.float32)
    Y_ALL = pd.to_numeric(df[TARGET], errors="raise").to_numpy(dtype=np.float32)
    if not np.isfinite(X_ALL).all() or not np.isfinite(Y_ALL).all():
        raise ValueError("Invalid training data.")
    if not 0 < config.val_size < 1 or not 0 < config.test_size < 1 or config.val_size + config.test_size >= 1:
        raise ValueError("Invalid split ratios.")
    if groups.isna().any():
        raise ValueError("cell_global_id contains missing values.")
    if groups.nunique() < 3:
        raise ValueError("At least three distinct battery IDs are required.")

    test_split = GroupShuffleSplit(
        n_splits=1, test_size=config.test_size, random_state=config.seed
    )
    train_val_idx, test_idx = next(test_split.split(X_ALL, Y_ALL, groups))

    # config.val_size is relative to the original dataset.
    val_split = GroupShuffleSplit(
        n_splits=1,
        test_size=config.val_size / (1 - config.test_size),
        random_state=config.seed + 1
    )
    train_local_idx, val_local_idx = next(val_split.split(
        X_ALL[train_val_idx], Y_ALL[train_val_idx], groups.iloc[train_val_idx]
    ))
    train_idx = train_val_idx[train_local_idx]
    val_idx = train_val_idx[val_local_idx]

    train_groups = set(groups.iloc[train_idx])
    val_groups = set(groups.iloc[val_idx])
    test_groups = set(groups.iloc[test_idx])
    assert train_groups.isdisjoint(val_groups)
    assert train_groups.isdisjoint(test_groups)
    assert val_groups.isdisjoint(test_groups)

    X_train, y_train = X_ALL[train_idx], Y_ALL[train_idx]
    X_val, y_val = X_ALL[val_idx], Y_ALL[val_idx]
    X_test, y_test = X_ALL[test_idx], Y_ALL[test_idx]

    print(f"Train      : {len(train_idx)} samples, {len(train_groups)} cells")
    print(f"Validation : {len(val_idx)} samples, {len(val_groups)} cells")
    print(f"Test       : {len(test_idx)} samples, {len(test_groups)} cells")

    return {
        "csv_sha256": csv_sha256(csv_filename),
        "X_train": X_train, "y_train": y_train, "train_groups": train_groups,
        "X_val": X_val, "y_val": y_val, "val_groups": val_groups,
        "X_test": X_test, "y_test": y_test, "test_groups": test_groups,
    }

def train_model(X_train_raw, y_train_raw, X_val_raw, y_val_raw, config):
    seed = config.seed
    set_seed(seed)

    # --------------------------------------------------------
    # X Scaling
    # --------------------------------------------------------
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train_raw)
    X_val = scaler.transform(X_val_raw)

    # --------------------------------------------------------
    # Tensor
    # --------------------------------------------------------
    X_train_t = torch.tensor(X_train, dtype=torch.float32)
    y_train_t = torch.tensor(y_train_raw, dtype=torch.float32).unsqueeze(1)
    X_val_t = torch.tensor(X_val, dtype=torch.float32).to(DEVICE)
    y_val_t = torch.tensor(y_val_raw, dtype=torch.float32).unsqueeze(1).to(DEVICE)

    # --------------------------------------------------------
    # DataLoader
    # --------------------------------------------------------
    dataset = TensorDataset(X_train_t, y_train_t)
    generator = torch.Generator()
    generator.manual_seed(seed)
    train_loader = DataLoader(
        dataset,
        batch_size=config.batch_size,
        shuffle=True,
        generator=generator
    )

    # --------------------------------------------------------
    # Model
    # --------------------------------------------------------
    model = SOHMLP(input_dim=X_train.shape[1]).to(DEVICE)

    with torch.no_grad():
        model.network[-1].bias.fill_(float(np.mean(y_train_raw)))

    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=config.scheduler_factor,
        patience=config.scheduler_patience,
        min_lr=config.min_lr
    )

    # --------------------------------------------------------
    # Training Variables
    # --------------------------------------------------------
    best_val_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    patience_counter = 0
    train_history = []
    val_history = []

    # ========================================================
    # TRAINING
    # ========================================================
    for epoch in range(1, config.max_epochs + 1):
        # ----------------------------------------------------
        # Train
        # ----------------------------------------------------
        model.train()
        total_train_loss = 0.0

        for batch_x, batch_y in train_loader:
            batch_x = batch_x.to(DEVICE)
            batch_y = batch_y.to(DEVICE)
            optimizer.zero_grad()

            prediction = model(batch_x)
            loss = criterion(prediction, batch_y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

            total_train_loss += loss.item() * batch_x.size(0)

        train_loss = total_train_loss / len(dataset)

        # ----------------------------------------------------
        # Validation
        # ----------------------------------------------------
        model.eval()

        with torch.no_grad():
            val_prediction = model(X_val_t)
            val_loss = criterion(val_prediction, y_val_t).item()

        train_history.append(train_loss)
        val_history.append(val_loss)

        # ----------------------------------------------------
        # Best Model
        # ----------------------------------------------------
        if val_loss < best_val_loss - 1e-5:
            best_val_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())
            patience_counter = 0
        else:
            patience_counter += 1

        # ----------------------------------------------------
        # Learning Rate Scheduler
        # ----------------------------------------------------
        old_lr = optimizer.param_groups[0]["lr"]
        scheduler.step(val_loss)
        new_lr = optimizer.param_groups[0]["lr"]

        # LR이 감소했으면
        # 새 learning rate가 학습할 시간을 다시 줌
        if new_lr < old_lr:
            patience_counter = 0

        # ----------------------------------------------------
        # Early Stopping
        # ----------------------------------------------------
        if epoch >= config.min_epochs and patience_counter >= config.early_stopping_patience:
            break

    # ========================================================
    # RESTORE BEST MODEL
    # ========================================================
    model.load_state_dict(best_state)
    model.eval()

    # --------------------------------------------------------
    # Final Validation Prediction
    # --------------------------------------------------------
    with torch.no_grad():
        prediction = model(X_val_t).cpu().numpy().flatten()

    return {
        "model": model,
        "scaler": scaler,
        "prediction": prediction,
        "train_history": train_history,
        "val_history": val_history
    }
def save_checkpoint(result, split, path):
    """Save model weights, feature order, scaler, and exact split identity."""
    model, scaler = result["model"], result["scaler"]
    checkpoint = {
        "format_version": 1,
        "architecture": "SOHMLP_16_8",
        "model_id": uuid.uuid4().hex,
        "features": list(FEATURES),
        "target": TARGET,
        "state_dict": {name: value.detach().cpu().clone()
                       for name, value in model.state_dict().items()},
        "scaler_mean": scaler.mean_.tolist(),
        "scaler_scale": scaler.scale_.tolist(),
        "train_feature_min": split["X_train"].min(axis=0).tolist(),
        "train_feature_max": split["X_train"].max(axis=0).tolist(),
        "training_cell_ids": sorted(map(str, split["train_groups"])),
        "validation_cell_ids": sorted(map(str, split["val_groups"])),
        "internal_test_cell_ids": sorted(map(str, split["test_groups"])),
        "training_csv_sha256": split["csv_sha256"],
    }
    torch.save(checkpoint, path)
    print(f"Saved {path}")
    return checkpoint

def save_report_plots(plot_importance, correlation_matrix, y_test, test_prediction,
                      output_dir="report_plots", dpi=300):
    """Save standalone report figures and a single ZIP for convenient download."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    saved_paths = []

    def save_figure(fig, filename):
        path = output_dir / filename
        fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        saved_paths.append(path)

    # Validation permutation importance (same values and error bars as dashboard).
    fig, ax = plt.subplots(figsize=(8.5, 4.8), layout="constrained")
    ax.barh(
        plot_importance["Feature"],
        plot_importance["Importance"],
        xerr=plot_importance["Std"],
        color="#4C78A8",
        alpha=0.85,
        capsize=4
    )
    ax.axvline(0, color="gray", linestyle="--", linewidth=1)
    ax.set_title("Permutation Feature Importance (Validation Set)", fontsize=13)
    ax.set_xlabel("Increase in MSE")
    ax.invert_yaxis()
    ax.set_axisbelow(True)
    ax.grid(axis="x", alpha=0.25)
    save_figure(fig, "feature_importance.png")

    # Pearson correlation is computed from the training features only.
    fig, ax = plt.subplots(figsize=(8.2, 6.6), layout="constrained")
    heatmap = ax.imshow(correlation_matrix, cmap="coolwarm", vmin=-1, vmax=1)
    names = correlation_matrix.columns.tolist()
    ax.set_xticks(np.arange(len(names)), labels=names, rotation=40, ha="right")
    ax.set_yticks(np.arange(len(names)), labels=names)
    ax.set_title("Feature Correlation (Train Set)", fontsize=13)
    for i in range(len(names)):
        for j in range(len(names)):
            value = correlation_matrix.iloc[i, j]
            ax.text(j, i, f"{value:.2f}" if np.isfinite(value) else "N/A",
                    ha="center", va="center",
                    color="white" if np.isfinite(value) and abs(value) >= 0.7 else "black",
                    fontsize=10)
    fig.colorbar(heatmap, ax=ax, label="Pearson correlation")
    save_figure(fig, "feature_correlation.png")

    # Held-out test predictions with identical axis scales and y=x reference.
    fig, ax = plt.subplots(figsize=(6.2, 6.0), layout="constrained")
    ax.scatter(y_test, test_prediction, color="#4C78A8", alpha=0.8, s=35,
               label="FP32 MLP")
    minimum = float(min(y_test.min(), test_prediction.min()))
    maximum = float(max(y_test.max(), test_prediction.max()))
    margin = max((maximum - minimum) * 0.04, 0.1)
    lower, upper = minimum - margin, maximum + margin
    ax.plot([lower, upper], [lower, upper], "--", color="gray",
            linewidth=1.2, label="Ideal prediction")
    ax.set(xlim=(lower, upper), ylim=(lower, upper),
           xlabel="Actual SOH (%)", ylabel="Predicted SOH (%)",
           title="Predicted vs Actual (Internal Test Set)")
    ax.set_aspect("equal", adjustable="box")
    ax.set_axisbelow(True)
    ax.grid(alpha=0.2)
    ax.legend(loc="best")
    save_figure(fig, "predicted_vs_actual.png")

    zip_path = output_dir.parent / f"{output_dir.name}.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in saved_paths:
            archive.write(path, arcname=path.name)
    print(f"Saved report plots to {output_dir}/ and {zip_path}")
    return [str(path) for path in saved_paths], str(zip_path)


def show_diagnostics(result, split, config, report_dir="report_plots"):
    """Validation importance, test metrics, six plots and downloadable report figures."""
    model, scaler = result["model"], result["scaler"]
    train_history, val_history = result["train_history"], result["val_history"]
    X_train = split["X_train"]
    X_val, y_val = split["X_val"], split["y_val"]
    X_test, y_test = split["X_test"], split["y_test"]
    with torch.no_grad():
        test_prediction = model(torch.tensor(scaler.transform(X_test),
                                             dtype=torch.float32, device=DEVICE)).cpu().numpy().flatten()
    # ============================================================
    # 7. PERMUTATION FEATURE IMPORTANCE (VALIDATION SET)
    # ============================================================
    # Use validation, not the held-out test set, for feature importance.
    importance_results = {feature: [] for feature in FEATURES}
    X_val_raw = X_val
    model.eval()

    # --------------------------------------------------------
    # Baseline prediction
    # --------------------------------------------------------
    X_val_scaled = scaler.transform(X_val_raw)
    X_val_t = torch.tensor(X_val_scaled, dtype=torch.float32).to(DEVICE)

    with torch.no_grad():
        baseline_prediction = model(X_val_t).cpu().numpy().flatten()

    baseline_mse = mean_squared_error(y_val, baseline_prediction)

    # Reproducible random generator
    rng = np.random.default_rng(config.seed + 1000)

    # ========================================================
    # Each Feature
    # ========================================================
    for feature_index, feature in enumerate(FEATURES):
        repeat_scores = []

        for _ in range(config.permutation_repeats):
            # 원본 validation 복사
            X_permuted = X_val_raw.copy()

            # 해당 feature만 shuffle
            shuffled_column = X_permuted[:, feature_index].copy()
            rng.shuffle(shuffled_column)
            X_permuted[:, feature_index] = shuffled_column

            # ------------------------------------------------
            # Scaling
            # ------------------------------------------------
            X_permuted_scaled = scaler.transform(X_permuted)
            X_permuted_t = torch.tensor(X_permuted_scaled, dtype=torch.float32).to(DEVICE)

            # ------------------------------------------------
            # Prediction
            # ------------------------------------------------
            with torch.no_grad():
                prediction = model(X_permuted_t).cpu().numpy().flatten()

            # ------------------------------------------------
            # Permuted MSE
            # ------------------------------------------------
            permuted_mse = mean_squared_error(y_val, prediction)

            # MSE가 얼마나 증가했는지
            importance = permuted_mse - baseline_mse
            repeat_scores.append(importance)

        # 30회 결과를 모두 저장
        importance_results[feature].extend(repeat_scores)
    # ============================================================
    # 8. FEATURE IMPORTANCE DATA
    # ============================================================

    feature_importance_df = pd.DataFrame({
        "Feature": FEATURES,
        "Importance": [np.mean(importance_results[feature]) for feature in FEATURES],
        "Std": [np.std(importance_results[feature]) for feature in FEATURES]
    })

    # 중요도가 낮은 feature부터 정렬
    feature_importance_df = feature_importance_df.sort_values(
        "Importance",
        ascending=True
    ).reset_index(drop=True)
    # ============================================================
    # 9. FP32 MODEL PERFORMANCE (HELD-OUT TEST SET)
    # ============================================================

    MSE = mean_squared_error(y_test, test_prediction)
    MAE = mean_absolute_error(y_test, test_prediction)
    R2 = r2_score(y_test, test_prediction)

    # Ignore samples with zero SOH when computing percentage errors.
    nonzero = y_test != 0
    error_rate = np.abs(y_test[nonzero] - test_prediction[nonzero]) / np.abs(y_test[nonzero]) * 100

    print(f"MSE     : {MSE:.6f}")
    print(f"MAE     : {MAE:.6f}")
    print(f"R²      : {R2:.6f}")

    if error_rate.size:
        print("\nError Rate Stats")
        print(f"Mean    : {np.mean(error_rate):.4f}%")
        print(f"Median  : {np.median(error_rate):.4f}%")
        print(f"Std     : {np.std(error_rate):.4f}%")
        print(f"Min     : {np.min(error_rate):.4f}%")
        print(f"Max     : {np.max(error_rate):.4f}%")
        print(f"95%     : {np.percentile(error_rate, 95):.4f}%")

    # ============================================================
    # 10. VISUALIZATION
    # ============================================================

    # ------------------------------------------------------------
    # Data for visualization
    # ------------------------------------------------------------
    residuals = y_test - test_prediction

    # ------------------------------------------------------------
    # Feature Importance
    # ------------------------------------------------------------
    plot_importance = feature_importance_df.sort_values("Importance", ascending=True)

    # ------------------------------------------------------------
    # Correlation
    # ------------------------------------------------------------
    correlation_matrix = pd.DataFrame(X_train, columns=FEATURES).corr()

    # ============================================================
    # 2 x 3 FIGURE
    # ============================================================
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))

    # ============================================================
    # 1. Error Rate Distribution
    # ============================================================
    ax = axes[0, 0]

    ax.hist(
        error_rate,
        bins=18,
        edgecolor="black",
        alpha=0.8
    )

    ax.axvline(
        np.mean(error_rate),
        linestyle="--",
        label=f"Mean: {np.mean(error_rate):.2f}%"
    )

    ax.axvline(
        np.median(error_rate),
        linestyle=":",
        label=f"Median: {np.median(error_rate):.2f}%"
    )

    ax.set_title("Error Rate Distribution", fontsize=11)
    ax.set_xlabel("Absolute Percentage Error (%)", fontsize=9)
    ax.set_ylabel("Count", fontsize=9)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.2)

    # ============================================================
    # 2. Predicted vs Actual
    # ============================================================
    ax = axes[0, 1]

    ax.scatter(
        y_test,
        test_prediction,
        alpha=0.7,
        s=20
    )

    minimum = min(y_test.min(), test_prediction.min())
    maximum = max(y_test.max(), test_prediction.max())

    ax.plot(
        [minimum, maximum],
        [minimum, maximum],
        linestyle="--"
    )

    ax.set_title("Predicted vs Actual", fontsize=11)
    ax.set_xlabel("Actual SOH (%)", fontsize=9)
    ax.set_ylabel("Predicted SOH (%)", fontsize=9)
    ax.grid(alpha=0.2)

    # ============================================================
    # 3. Feature Importance
    # ============================================================
    ax = axes[0, 2]

    ax.barh(
        plot_importance["Feature"],
        plot_importance["Importance"],
        xerr=plot_importance["Std"],
        alpha=0.8
    )

    ax.axvline(0, linestyle="--", linewidth=1)
    ax.set_title("Permutation Feature Importance", fontsize=11)
    ax.set_xlabel("Increase in MSE", fontsize=9)
    ax.tick_params(axis="y", labelsize=6)
    ax.tick_params(axis="x", labelsize=8)
    ax.grid(axis="x", alpha=0.2)

    # 가장 중요하지 않은 feature가 위쪽
    ax.invert_yaxis()

    # ============================================================
    # 4. Correlation Heatmap
    # ============================================================
    ax = axes[1, 0]

    heatmap = ax.imshow(
        correlation_matrix,
        cmap="coolwarm",
        vmin=-1,
        vmax=1,
        aspect="auto"
    )

    ax.set_title("Feature Correlation", fontsize=11)
    ax.set_xticks(np.arange(len(FEATURES)))
    ax.set_yticks(np.arange(len(FEATURES)))

    ax.set_xticklabels(
        FEATURES,
        rotation=90,
        fontsize=5
    )

    ax.set_yticklabels(FEATURES, fontsize=5)

    fig.colorbar(
        heatmap,
        ax=ax,
        fraction=0.046,
        pad=0.04
    )

    # ============================================================
    # 5. Loss Curve
    # ============================================================
    ax = axes[1, 1]

    ax.plot(range(1, len(train_history) + 1), train_history, label="Train")
    ax.plot(range(1, len(val_history) + 1), val_history, label="Validation")

    ax.set_yscale("log")
    ax.set_title("Training / Validation Loss", fontsize=11)
    ax.set_xlabel("Epoch", fontsize=9)
    ax.set_ylabel("MSE Loss", fontsize=9)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.2)

    # ============================================================
    # 6. Residual Plot
    # ============================================================
    ax = axes[1, 2]

    ax.scatter(
        test_prediction,
        residuals,
        alpha=0.7,
        s=20
    )

    ax.axhline(0, linestyle="--")
    ax.set_title("Residual Plot", fontsize=11)
    ax.set_xlabel("Predicted SOH (%)", fontsize=9)
    ax.set_ylabel("Actual - Predicted", fontsize=9)
    ax.grid(alpha=0.2)

    # ============================================================
    # Layout
    # ============================================================
    plt.tight_layout(pad=1.5)
    plt.show()

    plot_files, report_zip = save_report_plots(
        plot_importance, correlation_matrix, y_test, test_prediction,
        output_dir=report_dir
    )
    return {
        "MSE": MSE, "MAE": MAE, "R2": R2,
        "feature_importance": feature_importance_df,
        "plot_files": plot_files, "report_plots_zip": report_zip
    }
