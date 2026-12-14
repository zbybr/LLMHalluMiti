"""Prepare separate reviewer and coordinator files for a blinded QA audit.

The input must include annotation provenance recovered from the original
records. Final labels alone are insufficient to identify automatic decisions.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
from pathlib import Path
import random

from revision_io import read_rows, write_table


def prepare(rows: list[dict[str, str]], per_stratum: int, seed: int):
    required = {"id", "dataset", "model_family", "stage", "label_source",
                "original_label", "question", "response", "reference"}
    if not rows or not required <= rows[0].keys():
        raise ValueError(f"input must include {', '.join(sorted(required))}")
    seen = set()
    strata = defaultdict(list)
    for row in rows:
        if not row["id"].strip() or row["id"] in seen:
            raise ValueError("missing or duplicate annotation ID")
        seen.add(row["id"])
        if row["label_source"] != "auto":
            continue
        keys = ("dataset", "model_family", "stage", "original_label")
        stratum = tuple(row[key].strip() for key in keys)
        if not all(stratum) or stratum[-1] not in {"correct", "incorrect"}:
            raise ValueError(f"incomplete stratum or nonbinary label: {row['id']}")
        strata[stratum].append(row)
    if not strata:
        raise ValueError("no automatically labeled items in the supplied provenance")
    rng = random.Random(seed)
    blinded, key = [], []
    for stratum in sorted(strata):
        pool = sorted(strata[stratum], key=lambda row: row["id"])
        sampled = rng.sample(pool, min(per_stratum, len(pool)))
        for row in sampled:
            item = hashlib.sha256(f"{seed}:{row['id']}".encode()).hexdigest()[:20]
            blinded.append(dict(audit_id=item, **{name: row[name] for name in
                                ("question", "response", "reference")}, label="", rationale=""))
            key.append(dict(audit_id=item, id=row["id"], dataset=stratum[0],
                            model_family=stratum[1], stage=stratum[2], original_label=stratum[3],
                            stratum_population=len(pool), stratum_sample=len(sampled)))
    rng.shuffle(blinded)
    return blinded, key


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--per-stratum", type=int, required=True)
    parser.add_argument("--seed", type=int, default=5962)
    args = parser.parse_args()
    if args.per_stratum < 1:
        parser.error("--per-stratum must be positive")
    _, rows = read_rows(args.input)
    blinded, key = prepare(rows, args.per_stratum, args.seed)
    files = {
        "qa_audit_reviewer_a.csv": blinded,
        "qa_audit_reviewer_b.csv": blinded,
        "qa_audit_coordinator_only.csv": key,
    }
    if any((args.output_dir / name).exists() for name in files):
        parser.error("audit destination already contains a reviewer or coordinator file")
    for name, data in files.items():
        write_table(args.output_dir / name, data, input_paths=(args.input,))
    print(f"Prepared {len(blinded)} answers for two independent reviewers.")


if __name__ == "__main__":
    main()
