#!/usr/bin/env python3
"""Audit three full EuroLLM-9B runs and export paired statistical inputs."""

import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path

from prepare_revision_analysis import cluster_key
from score_colab_eurollm_9b import CHUNK, METHOD, MODEL, PRECISIONS, REVISION, load_dataset, validate_checkpoint
from score_main import sha256

PREDICATES = {"şaşırdı", "tepki gösterdi", "inanıyor"}


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def audit(output):
    dataset, digest = load_dataset()
    cluster_ids = {}
    paired = []
    for source in dataset:
        key = cluster_key(source)
        cluster = cluster_ids.setdefault(key, len(cluster_ids) + 1)
        paired.append({"pair_id": source["pair_id"], "category": source["category"],
                       "cluster": cluster, "in_previous_four": int(source["in_previous_four"]),
                       "predicate_flag": int(source["category"] == "nominalization"
                                             and source["critical_region"] in PREDICATES),
                       "critical_region": source["critical_region"]})
    resource_rows = []
    checkpoint_hashes = {}
    for precision in PRECISIONS:
        directory = output / "full" / precision
        environment = json.loads((directory / "environment.json").read_text(encoding="utf-8"))
        identity = environment["identity"]
        if (identity["model"] != MODEL or identity["revision"] != REVISION
                or identity["precision"] != precision or identity["method"] != METHOD
                or identity["dataset_sha256"] != digest or identity["chunk_size"] != CHUNK):
            raise ValueError(f"Invalid identity for {precision}")
        if not environment.get("weights") or not environment["weights"].get("bytes"):
            raise ValueError(f"Serialized weight measurement missing for {precision}")
        expected_parts = [dataset[i:i + CHUNK] for i in range(0, len(dataset), CHUNK)]
        files = sorted(directory.glob("chunk_*.json"))
        if len(files) != len(expected_parts):
            raise ValueError(f"{precision}: expected {len(expected_parts)} checkpoints, got {len(files)}")
        checkpoint_hashes[precision] = {}
        for index, (path, part) in enumerate(zip(files, expected_parts, strict=True)):
            if path.name != f"chunk_{index:04d}.json" or not validate_checkpoint(path, part, identity):
                raise ValueError(f"Invalid chunk ordering: {path}")
            chunk = json.loads(path.read_text(encoding="utf-8"))
            if chunk["chunk_index"] != index:
                raise ValueError(f"Invalid chunk index: {path}")
            checkpoint_hashes[precision][path.name] = sha256(path)
            m = chunk["metrics"]
            resource_rows.append({"precision": precision, "chunk": index,
                                  "scoring_seconds": m["scoring_seconds"], "pairs": m["pairs"],
                                  "tokens": m["tokens"], "peak_gpu_allocated_bytes": m["peak_gpu_allocated_bytes"],
                                  "peak_gpu_reserved_bytes": m["peak_gpu_reserved_bytes"],
                                  "peak_cpu_rss_bytes": m["peak_cpu_rss_bytes"],
                                  "model_memory_footprint_bytes": environment["model_memory_footprint_bytes"],
                                  "serialized_weight_bytes": environment["weights"]["bytes"],
                                  "loading_seconds": environment["loading_seconds"]})
            for offset, score in enumerate(chunk["rows"]):
                row = paired[index * CHUNK + offset]
                if score["pair_id"] != row["pair_id"] or score["category"] != row["category"]:
                    raise ValueError("Score and source mismatch")
                good, bad = score["good"], score["bad"]
                if precision == "fp16":
                    row["good_token_ids"] = json.dumps(good["token_ids"], separators=(",", ":"))
                    row["bad_token_ids"] = json.dumps(bad["token_ids"], separators=(",", ":"))
                    row["length_difference"] = good["n_tokens"] - bad["n_tokens"]
                elif (json.dumps(good["token_ids"], separators=(",", ":")) != row["good_token_ids"]
                      or json.dumps(bad["token_ids"], separators=(",", ":")) != row["bad_token_ids"]):
                    raise ValueError(f"Tokenization changed for {row['pair_id']}")
                for method in ("mean", "total"):
                    margin = score[f"{method}_margin"]
                    if (not math.isclose(margin, good[f"{method}_logp"] - bad[f"{method}_logp"], abs_tol=1e-5)
                            or score[f"{method}_correct"] != (margin > 0)):
                        raise ValueError("Score and decision mismatch")
                    row[f"{precision}_{method}_margin"] = margin
                    row[f"{precision}_{method}_decision"] = (margin > 0) - (margin < 0)
                if good["n_tokens"] == bad["n_tokens"]:
                    # An equal positive divisor cannot change a ranking.
                    if row[f"{precision}_mean_decision"] != row[f"{precision}_total_decision"]:
                        raise ValueError("Mean and Total disagree at equal token length")

    # Keep token ID arrays in the checkpoint archive, not the compact R input.
    for row in paired:
        del row["good_token_ids"]
        del row["bad_token_ids"]
    analysis = output / "statistical_analysis"
    write_csv(analysis / "pair_input.csv", paired)
    write_csv(analysis / "runtime_chunks.csv", resource_rows)
    aggregate = []
    by_precision = {p: [r for r in resource_rows if r["precision"] == p] for p in PRECISIONS}
    for precision in PRECISIONS:
        rr = by_precision[precision]
        aggregate.append({"precision": precision, "pairs": sum(r["pairs"] for r in rr),
                          "tokens": sum(r["tokens"] for r in rr),
                          "scoring_seconds": sum(r["scoring_seconds"] for r in rr),
                          "peak_gpu_allocated_bytes": max(r["peak_gpu_allocated_bytes"] for r in rr),
                          "peak_gpu_reserved_bytes": max(r["peak_gpu_reserved_bytes"] for r in rr),
                          "peak_cpu_rss_bytes": max(r["peak_cpu_rss_bytes"] for r in rr),
                          "model_memory_footprint_bytes": rr[0]["model_memory_footprint_bytes"],
                          "serialized_weight_bytes": rr[0]["serialized_weight_bytes"],
                          "loading_seconds": rr[0]["loading_seconds"]})
    baseline = aggregate[0]
    for row in aggregate:
        row["weight_reduction_pct"] = 100 * (1 - row["serialized_weight_bytes"] / baseline["serialized_weight_bytes"])
        row["gpu_allocated_reduction_pct"] = 100 * (1 - row["peak_gpu_allocated_bytes"] / baseline["peak_gpu_allocated_bytes"])
        row["scoring_speedup"] = baseline["scoring_seconds"] / row["scoring_seconds"]
        row["tokens_per_second"] = row["tokens"] / row["scoring_seconds"]
    write_csv(analysis / "resource_comparison.csv", aggregate)
    report = {"model": MODEL, "revision": REVISION, "dataset_sha256": digest,
              "dataset_count": len(dataset), "category_counts": dict(Counter(r["category"] for r in paired)),
              "cluster_count": len(cluster_ids), "singleton_clusters": sum(v == 1 for v in Counter(r["cluster"] for r in paired).values()),
              "checkpoint_sha256": checkpoint_hashes}
    (analysis / "audit.json").write_text(json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Audited {len(paired)} pairs, {len(cluster_ids)} clusters, 3 precisions")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    audit(parser.parse_args().output)
