"""Fetch and normalize the public UCI German Credit dataset for this project."""

from __future__ import annotations

import io
import json
import zipfile
from datetime import UTC, datetime
from pathlib import Path
from urllib.request import urlopen

import pandas as pd

from app.data.german_credit import RAW_COLUMNS, TARGET_COLUMN, TARGET_MAP, UCI_DATASET_URL

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIRECTORY = PROJECT_ROOT / "data" / "raw"


def fetch_dataset(destination: Path = DEFAULT_DATA_DIRECTORY) -> Path:
    """Download UCI data, validate it, and atomically write its normalized CSV."""

    with urlopen(UCI_DATASET_URL, timeout=30) as response:  # noqa: S310
        archive_bytes = response.read()

    with zipfile.ZipFile(io.BytesIO(archive_bytes)) as archive:
        source_name = next(
            (name for name in archive.namelist() if name.lower().endswith("german.data")),
            None,
        )
        if source_name is None:
            raise ValueError("UCI archive does not contain german.data")
        raw_text = archive.read(source_name).decode("ascii")

    frame = pd.read_csv(io.StringIO(raw_text), sep=r"\s+", names=RAW_COLUMNS, header=None)
    if len(frame) != 1000:
        raise ValueError(f"expected 1000 UCI rows, received {len(frame)}")

    frame[TARGET_COLUMN] = frame.pop("raw_class").astype(str).map(TARGET_MAP)
    if frame[TARGET_COLUMN].isna().any():
        raise ValueError("UCI dataset contains an unknown class label")
    frame[TARGET_COLUMN] = frame[TARGET_COLUMN].astype(int)

    destination.mkdir(parents=True, exist_ok=True)
    csv_path = destination / "german_credit.csv"
    temporary_csv_path = destination / "german_credit.csv.tmp"
    metadata_path = destination / "german_credit.metadata.json"
    temporary_metadata_path = destination / "german_credit.metadata.json.tmp"

    frame.to_csv(temporary_csv_path, index=False)
    temporary_csv_path.replace(csv_path)

    metadata = {
        "source_url": UCI_DATASET_URL,
        "retrieved_at": datetime.now(UTC).isoformat(),
        "row_count": len(frame),
        "target_column": TARGET_COLUMN,
        "target_mapping": TARGET_MAP,
        "columns": frame.columns.tolist(),
    }
    temporary_metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    temporary_metadata_path.replace(metadata_path)
    return csv_path


def main() -> None:
    """Fetch the normalized dataset and report the local paths."""

    csv_path = fetch_dataset()
    print(f"Fetched {len(pd.read_csv(csv_path))} rows to {csv_path}")
    print(f"Metadata written to {csv_path.with_name('german_credit.metadata.json')}")


if __name__ == "__main__":
    main()
