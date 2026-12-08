"""Generate real dataset statistics for the network intelligence dashboard."""

import json
from collections import Counter
from pathlib import Path

import joblib
import pandas as npd


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = PROJECT_ROOT / "MachineLearningCVE"
OUTPUT_PATH = PROJECT_ROOT / "research" / "tables" / "dataset_stats.json"
SAMPLE_SIZE = 500_000
SAMPLE_RANDOM_STATE = 42
CHUNK_SIZE = 25_000
LEAKAGE_COLUMNS = {
    "Flow ID",
    "Source IP",
    "Destination IP",
    "Timestamp",
    "Fwd Header Length.1",
}
CSV_FILES = (
    "Monday-WorkingHours.pcap_ISCX.csv",
    "Tuesday-WorkingHours.pcap_ISCX.csv",
    "Wednesday-workingHours.pcap_ISCX.csv",
    "Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv",
    "Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv",
    "Friday-WorkingHours-Morning.pcap_ISCX.csv",
    "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv",
    "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv",
)


def count_labels() -> tuple[Counter[str], int]:
    counts: Counter[str] = Counter()
    total = 0
    for filename in CSV_FILES:
        path = DATA_DIR / filename
        for chunk in npd.read_csv(path, usecols=lambda name: name.strip() == "Label", chunksize=CHUNK_SIZE, low_memory=False):
            chunk.columns = chunk.columns.str.strip()
            labels = chunk["Label"].astype("string").str.strip().dropna()
            counts.update(labels.value_counts().to_dict())
            total += len(labels)
    return counts, total


def allocate_quotas(label_counts: Counter[str]) -> dict[str, int]:
    labels = sorted(label_counts)
    proportions = [label_counts[label] * SAMPLE_SIZE / sum(label_counts.values()) for label in labels]
    quotas = [int(value) for value in proportions]
    remaining = SAMPLE_SIZE - sum(quotas)

    remainders = sorted(
        range(len(labels)),
        key=lambda index: proportions[index] - quotas[index],
        reverse=True,
    )
    for index in remainders[:remaining]:
        quotas[index] += 1

    return dict(zip(labels, quotas))


def first_rows() -> list[dict[str, object]]:
    path = DATA_DIR / CSV_FILES[0]
    frame = npd.read_csv(path, nrows=5, low_memory=False)
    frame.columns = frame.columns.str.strip()
    preview_columns = ["Destination Port", "Flow Duration", "Fwd Packet Length Mean", "Flow Bytes/s", "Label"]
    return frame[[column for column in preview_columns if column in frame.columns]].where(npd.notna(frame), None).to_dict(orient="records")


def main() -> None:
    label_counts, full_record_count = count_labels()
    sample_counts = allocate_quotas(label_counts)

    model_path = PROJECT_ROOT / "ml" / "artifacts" / "models" / "best_multiclass_model.pkl"
    model = joblib.load(model_path)
    feature_count = len(model.feature_names_in_)

    stats = {
        "total_records": SAMPLE_SIZE,
        "full_dataset_records": full_record_count,
        "total_features": feature_count,
        "class_distribution": sample_counts,
        "first_rows": first_rows(),
        "sample_random_state": SAMPLE_RANDOM_STATE,
        "class_count": len(sample_counts),
    }
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"Dataset stats saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
