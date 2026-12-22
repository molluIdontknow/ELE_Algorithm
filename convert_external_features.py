"""Convert firmware SOH_features_*.zip to the ELEcourse.csv column format.

Example:
    python convert_external_features.py SOH_features_cellC_RPT1.zip --output external_test.csv
"""
import argparse
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

FEATURE_MAP = {
    "f1_avgV_chg_CC_0p6A_V": "cc_mean_voltage_0p6A",
    "f2_DCIR_10s_SOC50_3A_mOhm": "dcirohm",
    "f3_DCIR_1s_SOC50_3A_mOhm": "soc50_3A_r1s",
    "f4_chg_0p6A_3p8to4p0V_s": "deltat023840",
    "f5_dsg_0p6A_4p0to3p8V_s": "dt02d_4038",
}
TARGET = "soh_label_pct"
COLUMNS = ["cell_global_id", *FEATURE_MAP.values(), TARGET]


def convert_zip(zip_path, basis="cell"):
    # Read only the summary inside the ZIP. No extraction of arbitrary paths.
    parts = []
    with zipfile.ZipFile(zip_path) as archive:
        members = [n for n in archive.namelist()
                   if Path(n).name == "features_summary.csv"
                   and not n.startswith("__MACOSX/")]
        if not members:
            raise ValueError("No features_summary.csv found inside ZIP.")
        for name in sorted(members):
            with archive.open(name) as handle:
                src = pd.read_csv(handle, dtype={"cell_id": str})
            required = {"cell_id", "RPT", "basis", *FEATURE_MAP.keys()}
            missing = sorted(required - set(src.columns))
            if missing:
                raise ValueError(f"{name}: missing columns {missing}")
            labels = src["basis"].astype(str).str.strip().str.casefold()
            if basis not in {"cell", "pack"}:
                raise ValueError("basis must be cell or pack.")
            selected = src.loc[labels.str.startswith("cell" if basis == "cell" else "pack+")].copy()
            if selected.empty:
                raise ValueError(f"{name}: no {basis} measurement rows.")
            if selected[["cell_id", "RPT"]].isna().any().any():
                raise ValueError(f"{name}: missing cell ID or RPT.")
            if set(map(tuple, selected[["cell_id", "RPT"]].to_numpy())) != set(
                    map(tuple, src[["cell_id", "RPT"]].to_numpy())):
                raise ValueError(f"{name}: {basis} measurement missing for one or more cell/RPT pairs.")
            parts.append(selected)

    selected = pd.concat(parts, ignore_index=True)
    if selected.duplicated(["cell_id", "RPT"]).any():
        raise ValueError("Multiple selected summaries for the same cell/RPT; resolve duplicates.")
    selected = selected.sort_values(["cell_id", "RPT"], kind="stable").reset_index(drop=True)

    out = pd.DataFrame({
        # Keep external experimental battery identifiers distinct from public-data IDs.
        "cell_global_id": "external_" + selected["cell_id"].astype(str)
    })
    for raw, destination in FEATURE_MAP.items():
        value = pd.to_numeric(selected[raw], errors="raise")
        if raw.endswith("_mOhm"):
            value = value / 1000.0  # mΩ -> Ω, matching ELEcourse.csv
        if not np.isfinite(value.to_numpy(dtype=float)).all():
            raise ValueError(f"Non-finite feature: {raw}")
        out[destination] = value

    # Ground truth is optional. This firmware column uses rated capacity (3.0 Ah),
    # which may differ from the public dataset's SOH reference capacity.
    if "SOH_rated_3p0Ah_pct" in selected:
        out[TARGET] = pd.to_numeric(selected["SOH_rated_3p0Ah_pct"], errors="raise")
    else:
        out[TARGET] = np.nan

    return out[COLUMNS]


def _read_unique_csv(zip_path, filename):
    """Read one named CSV without extracting archive contents."""
    with zipfile.ZipFile(zip_path) as archive:
        matches = [name for name in archive.namelist()
                   if Path(name).name == filename
                   and not name.startswith("__MACOSX/")]
        if len(matches) != 1:
            raise ValueError(f"{zip_path}: expected exactly one {filename}; found {len(matches)}.")
        with archive.open(matches[0]) as handle:
            return pd.read_csv(handle, dtype={"cell_id": str})


def _finite_numeric(series, name, nonnegative=False):
    values = pd.to_numeric(series, errors="raise").to_numpy(dtype=float)
    if not np.isfinite(values).all() or (nonnegative and (values < 0).any()):
        raise ValueError(f"Invalid numeric values: {name}.")
    return values


def convert_dcir_zip(dcir_zip, baseline_zip, *, basis="cell", mode="mean",
                     reuse_baseline_soh=False):
    """Combine a DCIR-only remeasurement with a same-cell full RPT.

    mode='mean' uses the firmware summary. mode='pulses' generates one
    sensitivity-check row per measured pulse, not independent RPT samples.
    A prior SOH label is reused only if explicitly requested. Returns the
    ELEcourse-format data and a separate, row-aligned provenance table.
    """
    if basis not in {"cell", "pack"}:
        raise ValueError("basis must be cell or pack.")
    if mode not in {"mean", "pulses"}:
        raise ValueError("mode must be mean or pulses.")

    src = _read_unique_csv(dcir_zip, "features_summary_DCIR.csv")
    required = {"cell_id", "date", "basis", "n_pulses",
                "f2_DCIR_10s_SOC50_3A_mOhm", "f3_DCIR_1s_SOC50_3A_mOhm"}
    if required - set(src.columns):
        raise ValueError(f"DCIR summary missing columns: {sorted(required - set(src.columns))}")
    labels = src["basis"].astype(str).str.strip().str.casefold()
    selected = src.loc[labels.str.startswith("cell" if basis == "cell" else "pack+")].copy()
    if len(selected) != 1:
        raise ValueError("DCIR ZIP must have exactly one selected cell/date summary.")
    row = selected.iloc[0]
    if pd.isna(row["cell_id"]) or not str(row["cell_id"]).strip() or pd.isna(row["date"]):
        raise ValueError("DCIR summary requires cell ID and date.")
    cell = "external_" + str(row["cell_id"])
    base = convert_zip(baseline_zip, basis=basis)
    base = base.loc[base["cell_global_id"] == cell].reset_index(drop=True)
    if len(base) != 1:
        raise ValueError(f"Baseline ZIP must contain exactly one full RPT for {cell} "
                         f"with basis={basis}; found {len(base)}.")

    detail = _read_unique_csv(dcir_zip, "DCIR_pulses_detail.csv")
    dcir10_col = f"R10s_{basis}_mOhm"
    dcir1_col = f"R1s_{basis}_mOhm"
    required_detail = {"pulse", dcir10_col, dcir1_col}
    if required_detail - set(detail.columns):
        raise ValueError(f"Pulse details missing columns: {sorted(required_detail - set(detail.columns))}")
    if detail.empty or detail["pulse"].isna().any() or detail["pulse"].duplicated().any():
        raise ValueError("Pulse IDs must be nonmissing and unique.")
    n_pulses = float(row["n_pulses"])
    if not np.isfinite(n_pulses) or n_pulses != len(detail):
        raise ValueError("Declared pulse count does not match DCIR_pulses_detail.csv.")
    r10 = _finite_numeric(detail[dcir10_col], dcir10_col, nonnegative=True)
    r1 = _finite_numeric(detail[dcir1_col], dcir1_col, nonnegative=True)
    avg10 = float(_finite_numeric(selected["f2_DCIR_10s_SOC50_3A_mOhm"],
                                  "f2 summary", nonnegative=True)[0])
    avg1 = float(_finite_numeric(selected["f3_DCIR_1s_SOC50_3A_mOhm"],
                                 "f3 summary", nonnegative=True)[0])
    # The firmware reports means to 0.1 mOhm. Allow its rounding and the
    # rounding of individual pulses, but fail on material summary mismatch.
    if abs(avg10 - r10.mean()) > 0.11 or abs(avg1 - r1.mean()) > 0.11:
        raise ValueError("DCIR summary mean disagrees with measured pulses.")
    for col, mean in (("f2_ohm", avg10), ("f3_ohm", avg1)):
        if col in selected:
            actual = _finite_numeric(selected[col], col, nonnegative=True)[0]
            if not np.isclose(actual, mean / 1000, rtol=0, atol=0.00005):
                raise ValueError(f"Inconsistent resistance units: {col}.")

    count = len(detail) if mode == "pulses" else 1
    out = pd.concat([base] * count, ignore_index=True)
    out["dcirohm"] = (r10 if mode == "pulses" else np.array([avg10])) / 1000
    out["soc50_3A_r1s"] = (r1 if mode == "pulses" else np.array([avg1])) / 1000
    # No newly measured capacity/SOH in this ZIP. Never silently carry over a label.
    if reuse_baseline_soh:
        label = float(base[TARGET].iloc[0])
        if not np.isfinite(label):
            raise ValueError("Cannot reuse a missing/non-finite prior SOH label.")
        label_source = "prior RPT label (assumed unchanged; not remeasured)"
    else:
        out[TARGET] = np.nan
        label_source = "unlabeled (no new capacity measurement)"

    provenance = pd.DataFrame({
        "output_row": np.arange(count),
        "cell_global_id": cell,
        "dcir_date": str(row["date"]),
        "dcir_zip": Path(dcir_zip).name,
        "baseline_zip": Path(baseline_zip).name,
        "basis": basis,
        "mode": mode,
        "pulse": detail["pulse"].to_numpy() if mode == "pulses" else ["mean"],
        "n_measured_pulses": len(detail),
        "independent_rpt": False,
        "label_source": label_source,
    })
    for col in ("SOC_est_pct", "rest_before_min", "path_R_mOhm", "file", "clock"):
        if col in detail:
            provenance[col] = (detail[col].to_numpy() if mode == "pulses"
                               else ["; ".join(detail[col].astype(str))])
    return out[COLUMNS], provenance


def prepare_external_csv(firmware_zip, baseline_zip=None, *, basis="cell",
                         dcir_mode="mean", reuse_baseline_soh=False,
                         output_csv="external_test.csv",
                         provenance_csv="external_test_provenance.csv"):
    """Notebook 02.5 entry point: convert full-RPT or DCIR-only firmware ZIP."""
    if Path(output_csv).resolve() == Path(provenance_csv).resolve():
        raise ValueError("Use different paths for model input and provenance CSV.")
    with zipfile.ZipFile(firmware_zip) as archive:
        names = {Path(name).name for name in archive.namelist()
                 if not name.startswith("__MACOSX/")}
    if {"features_summary.csv", "features_summary_DCIR.csv"} <= names:
        raise ValueError("ZIP contains both summary types; pass a separate, unambiguous ZIP.")
    if "features_summary_DCIR.csv" in names:
        if baseline_zip is None:
            raise ValueError("DCIR-only ZIP requires a same-cell full-RPT baseline ZIP "
                             "for f1, f4 and f5.")
        out, provenance = convert_dcir_zip(
            firmware_zip, baseline_zip, basis=basis, mode=dcir_mode,
            reuse_baseline_soh=reuse_baseline_soh,
        )
        print("DCIR-only remeasurement: f1/f4/f5 reused from the prior full RPT.")
        print("DCIR pulse rows are repeated measurements of the same cell, not independent RPTs.")
        print("SOH label:", provenance["label_source"].iloc[0])
    elif "features_summary.csv" in names:
        out = convert_zip(firmware_zip, basis=basis)
        provenance = pd.DataFrame({
            "output_row": np.arange(len(out)),
            "cell_global_id": out["cell_global_id"],
            "firmware_zip": Path(firmware_zip).name,
            "basis": basis,
            "mode": "full_rpt",
            "label_source": np.where(out[TARGET].notna(), "firmware rated-capacity label",
                                     "unlabeled"),
        })
    else:
        raise ValueError("No supported firmware feature summary in ZIP.")
    out.to_csv(output_csv, index=False)
    provenance.to_csv(provenance_csv, index=False)
    print(f"Saved {output_csv}: {len(out)} row(s), basis={basis}")
    print(f"Saved {provenance_csv}: measurement and label provenance")
    return out, provenance


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("zip_file", help="Firmware ZIP containing features_summary.csv")
    parser.add_argument("--output", default="external_test.csv")
    parser.add_argument("--basis", default="cell", choices=["cell", "pack"],
                        help="cell: corrected estimate (default); pack: board measurement.")
    args = parser.parse_args()
    converted = convert_zip(args.zip_file, args.basis)
    converted.to_csv(args.output, index=False)
    print(f"Saved {args.output}: {len(converted)} sample(s), basis={args.basis}")
    print(converted.to_string(index=False))
    print("NOTE: external SOH label uses rated 3.0 Ah, not necessarily the training reference.")
    print("Do not treat PACK+ and corrected cell rows as independent experiments.")


if __name__ == "__main__":
    main()
