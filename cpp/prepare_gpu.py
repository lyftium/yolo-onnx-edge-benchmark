"""Create a private input bundle for the independent TensorRT replay."""

import json
import sys
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from yolo_edge_bench.labelled import SHARD, verify, prepare

source = Path(sys.argv[1])
verify(source, SHARD)
batches = pq.ParquetFile(source).iter_batches(batch_size=32)
rows = (row for batch in batches for row in batch.to_pylist())
reference = json.loads(Path("results/paired.json").read_text())
for uid in reference["calibration_ids"]:
    assert next(rows)["image_id"] == uid
images = []
ids = []
for ref in reference["records"][:64]:
    row = next(rows)
    assert row["image_id"] == ref["image_id"]
    images.append((prepare(row)[0] * 255).round().astype(np.uint8))
    ids.append(row["image_id"])
np.savez_compressed(sys.argv[2], images=np.concatenate(images), ids=ids)
