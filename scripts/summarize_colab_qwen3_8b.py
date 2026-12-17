#!/usr/bin/env python3
"""Verify complete CUDA checkpoints and tabulate paired BF16/NF4 accuracy."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

from score_colab_qwen3_8b import CHUNK, dataset


def load_scores(output, precision, rows):
    directory = output / "full" / precision
    expected = [rows[i:i + CHUNK] for i in range(0, len(rows), CHUNK)]
    files = sorted(directory.glob("chunk_*.json"))
    if len(files) != len(expected):
        raise ValueError(f"{precision}: {len(files)}/{len(expected)} chunks; full run incomplete")
    scored = {}
    identity = None
    for index, (path, part) in enumerate(zip(files, expected)):
        if path.name != f"chunk_{index:04d}.json":
            raise ValueError(f"Unexpected chunk order: {path}")
        chunk = json.loads(path.read_text(encoding="utf-8"))
        if chunk["chunk_index"] != index or [r["pair_id"] for r in chunk["rows"]] != [r["pair_id"] for r in part]:
            raise ValueError(f"Chunk content mismatch: {path}")
        if identity is None:
            identity = chunk["identity"]
        if chunk["identity"] != identity or chunk["identity"]["precision"] != precision:
            raise ValueError(f"Mixed experiment identities: {path}")
        scored.update({record["pair_id"]: record for record in chunk["rows"]})
    return scored, identity


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    rows, digest = dataset()
    bf16, reference = load_scores(args.output, "bf16", rows)
    nf4, quantized = load_scores(args.output, "nf4", rows)
    if reference["dataset_sha256"] != digest or quantized["dataset_sha256"] != digest:
        raise ValueError("Checkpoint dataset does not match the current manifest")
    if reference["model"] != quantized["model"] or reference["revision"] != quantized["revision"]:
        raise ValueError("Different source models cannot form a paired comparison")
    category_ids = defaultdict(list)
    for row in rows:
        category_ids[row["category"]].append(row["pair_id"])
    category_ids["ALL"] = [row["pair_id"] for row in rows]
    tables = []
    for category, ids in category_ids.items():
        for measure in ("mean", "total"):
            before = sum(bf16[pid][f"{measure}_correct"] for pid in ids)
            after = sum(nf4[pid][f"{measure}_correct"] for pid in ids)
            changed = sum(bf16[pid][f"{measure}_correct"] != nf4[pid][f"{measure}_correct"] for pid in ids)
            tables.append({
                "category": category, "measure": measure, "n": len(ids),
                "bf16_correct": before, "nf4_correct": after,
                "bf16_accuracy": before / len(ids), "nf4_accuracy": after / len(ids),
                "nf4_minus_bf16_pp": 100 * (after - before) / len(ids),
                "changed_preferences": changed,
            })
    target = args.output / "qwen3_8b_accuracy.csv"
    with target.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(tables[0]))
        writer.writeheader()
        writer.writerows(tables)
    print(f"Verified {len(rows)} paired scores for both precisions; wrote {target}")


if __name__ == "__main__":
    main()
