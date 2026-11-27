"""Regenerate the split definitions in splits/ from the dataset's files.csv.

Usage:
    python scripts/make_splits.py /path/to/bowel-sounds/data [out_dir]

The data folder is the Kaggle "Bowel sounds" release (version 2): 1,606 WAV files,
their label CSVs and files.csv. Only file names and the official train/test column are
read here, so the output is identical to splits/ in this repository.
"""
import os
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bsbench"))
import bsbench_core as core  # noqa: E402

data_dir = sys.argv[1]
out = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(__file__).resolve().parents[1] / "splits"
out.mkdir(parents=True, exist_ok=True)

full = core.load_index(data_dir)          # 1,606 clips, 19 letters
idx = core.main_index(full)               # 1,487 clips, 18 subjects (q removed)

rows = []


def add(sp):
    for role in ("train", "val", "test"):
        for r in sp[role]:
            rows.append(dict(protocol=sp["protocol"], k=sp["k"], seed=sp["seed"], heldout=sp["heldout"],
                             role=role, clip=full.loc[r, "clip"]))


for k in range(3):
    add(core.make_split(idx, "official", k))
    add(core.make_split(idx, "random", k))
add(core.make_split(full, "official_full", 0))
for k in range(len(core.groups_sorted(idx))):
    add(core.make_split(idx, "loso", k))

pd.DataFrame(rows).to_csv(out / "splits.csv", index=False)
(full[full["letter"] == "q"][["clip", "dup_partner", "official"]]
 .rename(columns={"dup_partner": "duplicate_of", "official": "official_split"})
 .to_csv(out / "excluded_q_clips.csv", index=False))
(full[["row", "clip", "letter", "official", "dup_partner"]]
 .rename(columns={"letter": "subject", "official": "official_split"})
 .to_csv(out / "clip_index.csv", index=False))
print(f"{len(full)} clips, {len(idx)} after removing q; wrote {out}")
