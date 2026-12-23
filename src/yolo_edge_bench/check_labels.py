"""Check COCO class numbering and coordinate conventions against a second conversion."""

from pathlib import Path
from zipfile import ZipFile

import numpy as np

from .labelled import CALIBRATION, EVALUATION, SHARD, verify

LABELS = "51a5175c894a7a1010f90eb4cba613473445f02633b684ed46c0292a997d0234"


def main():
    import pyarrow.parquet as pq

    verify(Path("val.parquet"), SHARD)
    verify(Path("labels.zip"), LABELS)
    table = pq.ParquetFile("val.parquet")
    batch = next(
        table.iter_batches(
            batch_size=CALIBRATION + EVALUATION, columns=["image_id", "width", "height", "objects"]
        )
    )
    if batch.num_rows != CALIBRATION + EVALUATION:
        raise ValueError("Incomplete batch")
    total = converted = matched = 0
    with ZipFile("labels.zip") as archive:
        for row in batch.to_pylist()[CALIBRATION:]:
            path = f"coco/labels/val2017/{row['image_id']:012d}.txt"
            lines = archive.read(path).decode().splitlines() if path in archive.NameToInfo else []
            candidates = [list(map(float, line.split())) for line in lines]
            converted += len(candidates)
            w, h = row["width"], row["height"]
            for cls, (x, y, u, v) in zip(
                row["objects"]["category"], row["objects"]["bbox"], strict=True
            ):
                total += 1
                target = np.array([cls, (x + u) / 2 / w, (y + v) / 2 / h, (u - x) / w, (v - y) / h])
                for i, box in enumerate(candidates):
                    if max(abs(target - box)) < 0.0001:
                        matched += 1
                        candidates.pop(i)
                        break
    print(dict(parquet=total, converted=converted, matched=matched))
    if not converted or matched != converted:
        raise SystemExit("Unmatched converted labels")


if __name__ == "__main__":
    main()
