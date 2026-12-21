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
