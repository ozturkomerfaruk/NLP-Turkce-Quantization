"""Build all 16 core TurBLiMP categories from the pinned upstream CSVs."""

import json
import urllib.request
from collections import Counter
from pathlib import Path

from prepare_dataset import ROOT, SOURCE_BASE, SOURCE_REVISION, read_unique_pairs, sha256, write_jsonl

RAW = ROOT / "data/full_16/raw"
OUT = ROOT / "data/full_16"
SOURCE_NAMES = {
    "subject_agreement": "subject_verb_agreement",
    "argument_structure_transitive": "argument_structure_transitive",
    "nominalization": "nominalization",
    "irregular_forms": "irregular_forms",
    "anaphor_agreement": "anaphor_agreement",
    "argument_structure_ditransitive": "argument_structure_ditransitive",
    "binding": "binding",
    "determiners": "determiners",
    "ellipsis": "ellipsis",
    "island_effects": "island_effects",
    "npi_licensing": "npi_licensing",
    "passives": "passives",
    "quantifiers": "quantifiers",
    "relative_clauses": "relative_clauses",
    "scrambling": "scrambling",
    "suspended_affixation": "suspended_affixation",
}


def main():
    frozen_manifest = OUT / "manifest.json"
    frozen_hashes = json.loads(frozen_manifest.read_text(encoding="utf-8"))["source_file_sha256"] if frozen_manifest.exists() else None
    previous = [json.loads(line) for line in (ROOT / "data/revision_v2/turblimp_3662.jsonl").open(encoding="utf-8")]
    previous_ids = {row["pair_id"] for row in previous}
    seen = set()
    rows = []
    hashes = {}
    statistics = {}
    for category, stem in SOURCE_NAMES.items():
        filename = f"augmented_{stem}.csv"
        path = RAW / filename
        if not path.is_file():
            RAW.mkdir(parents=True, exist_ok=True)
            request = urllib.request.Request(SOURCE_BASE + filename, headers={"User-Agent": "turblimp-research/1.0"})
            temporary = path.with_suffix(".csv.tmp")
            try:
                with urllib.request.urlopen(request, timeout=60) as source, temporary.open("wb") as target:
                    while block := source.read(1024 * 1024):
                        target.write(block)
                temporary.replace(path)
            finally:
                temporary.unlink(missing_ok=True)
        hashes[filename] = sha256(path)
        if frozen_hashes is not None and hashes[filename] != frozen_hashes[filename]:
            raise ValueError(f"Pinned source CSV changed: {path}")
        unique, stats = read_unique_pairs(path, category, seen)
        statistics[category] = stats
        rows.extend({**row, "in_previous_four": row["pair_id"] in previous_ids} for row in unique)

    # The former four categories must be preserved as an exact sentence-pair subset.
    by_id = {row["pair_id"]: row for row in rows}
    if len(by_id) != len(rows) or len(SOURCE_NAMES) != 16:
        raise ValueError("Duplicate IDs or unexpected category count")
    for old in previous:
        new = by_id.get(old["pair_id"])
        if new is None or (new["sentence_good"], new["sentence_bad"]) != (old["sentence_good"], old["sentence_bad"]):
            raise ValueError(f"Previous four-category pair changed: {old['pair_id']}")

    OUT.mkdir(parents=True, exist_ok=True)
    dataset = OUT / "turblimp_16.jsonl"
    write_jsonl(dataset, rows)
    manifest = {
        "source_repo": "ezgibasar/TurBLiMP",
        "source_revision": SOURCE_REVISION,
        "dataset": {"file": dataset.name, "sha256": sha256(dataset), "count": len(rows)},
        "category_order": list(SOURCE_NAMES),
        "category_counts": dict(Counter(row["category"] for row in rows)),
        "source_file_sha256": hashes,
        "source_statistics": statistics,
        "previous_four_count": sum(row["in_previous_four"] for row in rows),
        "deduplication": "Exact ordered (good,bad) pairs, within and across categories; original four categories first",
    }
    if manifest["previous_four_count"] != 3662:
        raise ValueError("Previous four-category coverage changed")
    (OUT / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"{len(rows)} pairs across 16 categories; SHA-256 {manifest['dataset']['sha256']}")


if __name__ == "__main__":
    main()
