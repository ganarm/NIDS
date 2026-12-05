"""Profile small CIC-IDS2017 samples for a data smoke test."""

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[3]
SAMPLE_SIZE = 10_000
INPUT_FILES = (
    Path("ml/data/raw/CIC-IDS2017/Monday-WorkingHours.pcap_ISCX.csv"),
    Path("ml/data/raw/CIC-IDS2017/Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv"),
)
REPORT_PATH = Path("ml/artifacts/reports/data_profiling_smoke_test.json")
LEAKAGE_COLUMNS = (
    "Flow ID",
    "Source IP",
    "Destination IP",
    "Timestamp",
    "Fwd Header Length.1",
)


def drop_leakage_columns(data: pd.DataFrame) -> pd.DataFrame:
    """Return a copy without known leakage columns, when present."""
    present_columns = [column for column in LEAKAGE_COLUMNS if column in data.columns]
    return data.drop(columns=present_columns).copy()


def _json_value(value: Any) -> Any:
    if pd.isna(value):
        return None
    if isinstance(value, np.generic):
        return value.item()
    return value


def profile_file(file_path: Path) -> dict[str, Any]:
    """Read and profile at most SAMPLE_SIZE rows from one CSV."""
    data = pd.read_csv(file_path, nrows=SAMPLE_SIZE)
    data.columns = data.columns.str.strip()

    missing_by_column = data.isna().sum()
    numeric_data = data.select_dtypes(include=[np.number])
    infinite_by_column = np.isinf(numeric_data).sum()
    duplicate_rows = int(data.duplicated().sum())
    data = data.replace([np.inf, -np.inf], np.nan)

    label_distribution: list[dict[str, Any]] = []
    if "Label" in data.columns:
        counts = data["Label"].value_counts(dropna=False)
        label_distribution = [
            {"label": _json_value(label), "count": int(count)}
            for label, count in counts.items()
        ]

    without_leakage = drop_leakage_columns(data)
    dropped_columns = [
        column for column in LEAKAGE_COLUMNS if column in data.columns
    ]

    return {
        "file": str(file_path),
        "rows_requested": SAMPLE_SIZE,
        "shape": {"rows": int(data.shape[0]), "columns": int(data.shape[1])},
        "missing_values": {
            "total": int(missing_by_column.sum()),
            "by_column": {
                str(column): int(count)
                for column, count in missing_by_column.items()
                if count
            },
        },
        "infinite_values": {
            "total": int(infinite_by_column.sum()),
            "by_column": {
                str(column): int(count)
                for column, count in infinite_by_column.items()
                if count
            },
        },
        "duplicate_rows": duplicate_rows,
        "label_distribution": label_distribution,
        "leakage_columns_dropped": dropped_columns,
        "shape_after_leakage_drop": {
            "rows": int(without_leakage.shape[0]),
            "columns": int(without_leakage.shape[1]),
        },
    }


def main() -> None:
    reports = [
        profile_file(PROJECT_ROOT / relative_path)
        for relative_path in INPUT_FILES
    ]
    report_path = PROJECT_ROOT / REPORT_PATH
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(reports, indent=2), encoding="utf-8")
    print(json.dumps(reports, indent=2))
    print(f"\nProfiling report saved to: {report_path}")


if __name__ == "__main__":
    main()
