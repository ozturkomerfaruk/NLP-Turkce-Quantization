#!/usr/bin/env python3
"""Pinned EuroLLM-9B TurBLiMP scoring on a Colab A100.

Each 100-pair checkpoint is atomic and verified before it is reused. Mean and
total log probabilities come from the same forward pass for each sentence.
"""

import argparse
import importlib.metadata
import json
import math
import os
import shutil
import tempfile
import threading
import time
import urllib.request
from pathlib import Path

from prepare_dataset import SOURCE_BASE
from prepare_revision_analysis import cluster_key
from score_main import ROOT, read_jsonl, sha256

MODEL = "utter-project/EuroLLM-9B"
REVISION = "86235dc27d03d13efe2dede31fcfdd54e0c77000"
DATA = ROOT / "data/full_16/turblimp_16.jsonl"
MANIFEST = ROOT / "data/full_16/manifest.json"
METHOD = "bos_context_no_eos_mean_total_fp32_cuda_v1"
CHUNK = 100
PRECISIONS = ("fp16", "int8", "nf4")


def load_dataset():
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    digest = sha256(DATA)
    rows = read_jsonl(DATA)
    if (digest != manifest["dataset"]["sha256"] or len(rows) != 15150
            or len(manifest["category_counts"]) != 16
            or len({row["pair_id"] for row in rows}) != len(rows)):
        raise ValueError("The fixed 16-category dataset or manifest is invalid")
    for filename, expected in manifest["source_file_sha256"].items():
        path = DATA.parent / "raw" / filename
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_suffix(path.suffix + ".tmp")
            try:
                request = urllib.request.Request(SOURCE_BASE + filename,
                                                 headers={"User-Agent": "turblimp-research/1.0"})
                with urllib.request.urlopen(request, timeout=60) as source, temporary.open("wb") as target:
                    shutil.copyfileobj(source, target)
                if sha256(temporary) != expected:
                    raise ValueError(f"Downloaded source CSV differs from manifest: {filename}")
                os.replace(temporary, path)
            finally:
                temporary.unlink(missing_ok=True)
        if sha256(path) != expected:
            raise ValueError(f"Pinned source CSV changed: {path}")
    return rows, digest


def select_rows(rows, mode):
    if mode == "full":
        return rows
    counts = {}
    selected = []
    for row in rows:
        category = row["category"]
        if counts.get(category, 0) < 2:
            selected.append(row)
            counts[category] = counts.get(category, 0) + 1
    if len(selected) != 32:
        raise ValueError("Pilot must contain two pairs per category")
    return selected


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        name = stream.name
        json.dump(value, stream, ensure_ascii=False, sort_keys=True)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(name, path)


def validate_checkpoint(path, expected, identity):
    if not path.exists():
        return False
    chunk = json.loads(path.read_text(encoding="utf-8"))
    records = chunk.get("rows", [])
    if (chunk.get("identity") != identity or len(records) != len(expected)
            or [r.get("pair_id") for r in records] != [r["pair_id"] for r in expected]):
        raise ValueError(f"Incompatible or incomplete checkpoint: {path}")
    for row in records:
        for side in ("good", "bad"):
            score = row[side]
            if (not score["token_ids"] or len(score["token_ids"]) != score["n_tokens"]
                    or not all(math.isfinite(score[k]) for k in ("total_logp", "mean_logp"))):
                raise ValueError(f"Invalid score in checkpoint: {path}")
        for method in ("mean", "total"):
            margin = row[f"{method}_margin"]
            if (not math.isfinite(margin) or row[f"{method}_correct"] != (margin > 0)
                    or row[f"{method}_tie"] != (margin == 0)):
                raise ValueError(f"Invalid decision in checkpoint: {path}")
    return True


class PeakRSS:
    def __init__(self):
        self.peak = 0
        self.stop = threading.Event()
        self.thread = None

    def __enter__(self):
        import psutil
        process = psutil.Process()

        def sample():
            while not self.stop.is_set():
                self.peak = max(self.peak, process.memory_info().rss)
                self.stop.wait(0.05)

        self.thread = threading.Thread(target=sample, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.stop.set()
        self.thread.join()


def score_sentence(token_ids, model, bos, torch):
    if not token_ids or bos in token_ids:
        raise ValueError("Empty sentence or unexpected BOS within sentence")
    inputs = torch.tensor([[bos] + token_ids[:-1]], dtype=torch.long, device="cuda")
    targets = torch.tensor(token_ids, dtype=torch.long, device="cuda").view(1, -1, 1)
    with torch.inference_mode():
        logits = model(inputs).logits.float()
        selected = torch.log_softmax(logits, dim=-1).gather(-1, targets).squeeze(-1)
        total = float(selected.sum(dtype=torch.float32).item())
    if not math.isfinite(total):
        raise ValueError("Nonfinite sentence score")
    return {"token_ids": token_ids, "n_tokens": len(token_ids),
            "total_logp": total, "mean_logp": total / len(token_ids)}


def saved_weight_metrics(model):
    """Measure actual serialized weights; never substitute source download size."""
    temporary = Path(tempfile.mkdtemp(prefix="eurollm-weights-"))
    try:
        model.save_pretrained(temporary, safe_serialization=True, max_shard_size="5GB")
        weights = sorted(temporary.glob("*.safetensors"))
        if not weights:
            raise ValueError("save_pretrained did not produce safetensors weights")
        return {"bytes": sum(p.stat().st_size for p in weights),
                "sha256": {p.name: sha256(p) for p in weights},
                "serialization": "save_pretrained safe_serialization=True"}
    finally:
        shutil.rmtree(temporary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--precision", required=True, choices=PRECISIONS)
    parser.add_argument("--mode", required=True, choices=("pilot", "full"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-chunks", type=int, default=None)
    parser.add_argument("--skip-weight-serialization", action="store_true",
                        help="Pilot only: omit the measured weight file size")
    args = parser.parse_args()
    if args.max_chunks is not None and args.max_chunks < 1:
        parser.error("--max-chunks must be positive")
    if args.skip_weight_serialization and args.mode != "pilot":
        parser.error("Weight serialization is required for full runs")

    all_rows, digest = load_dataset()
    rows = select_rows(all_rows, args.mode)
    directory = args.output / args.mode / args.precision
    directory.mkdir(parents=True, exist_ok=True)
    identity = {"model": MODEL, "revision": REVISION, "precision": args.precision,
                "method": METHOD, "dataset_sha256": digest,
                "scoring_code_sha256": sha256(Path(__file__)), "chunk_size": CHUNK,
                "quantization": {"fp16": None,
                                 "int8": "bitsandbytes-llm-int8-threshold-6-fp16-residual",
                                 "nf4": "bitsandbytes-nf4-double-quant-fp16-compute"}[args.precision]}
    parts = [rows[i:i + CHUNK] for i in range(0, len(rows), CHUNK)]
    pending = [(i, part) for i, part in enumerate(parts)
               if not validate_checkpoint(directory / f"chunk_{i:04d}.json", part, identity)]
    print(f"{args.mode}/{args.precision}: {len(parts)-len(pending)}/{len(parts)} chunks complete", flush=True)
    if not pending:
        return
    if args.mode == "full":
        pilot = select_rows(all_rows, "pilot")
        if not validate_checkpoint(args.output / "pilot" / args.precision / "chunk_0000.json", pilot, identity):
            raise ValueError("Complete the matching pilot before a full run")

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    if not torch.cuda.is_available() or torch.cuda.get_device_name(0).find("A100") < 0:
        raise RuntimeError("Select a Colab A100 GPU")
    # The pinned EuroLLM tokenizer has a SentencePiece model. Colab's protobuf
    # runtime can be older than the fast-tokenizer conversion helper's gencode.
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, token=True,
                                              use_fast=False)
    bos = tokenizer.bos_token_id
    if bos is None or tokenizer.eos_token_id == bos:
        raise ValueError("EuroLLM tokenizer BOS must be distinct from EOS")
    options = {"revision": REVISION, "token": True, "dtype": torch.float16,
               "device_map": {"": 0}, "low_cpu_mem_usage": True}
    if args.precision == "int8":
        options["quantization_config"] = BitsAndBytesConfig(
            load_in_8bit=True, llm_int8_threshold=6.0)
    elif args.precision == "nf4":
        options["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16)
    started = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(MODEL, **options).eval()
    load_seconds = time.perf_counter() - started
    if model.config.bos_token_id != bos:
        raise ValueError("Model and tokenizer disagree on BOS")
    print(f"Loaded {MODEL}@{REVISION} in {load_seconds:.1f}s; BOS={bos}", flush=True)

    environment = {"model": MODEL, "revision": REVISION, "precision": args.precision,
                   "gpu": torch.cuda.get_device_name(0), "gpu_total_bytes": torch.cuda.get_device_properties(0).total_memory,
                   "torch": torch.__version__, "transformers": importlib.metadata.version("transformers"),
                   "bitsandbytes": importlib.metadata.version("bitsandbytes"),
                   "tokenizer_bos": bos, "tokenizer_eos": tokenizer.eos_token_id,
                   "loading_seconds": load_seconds, "model_memory_footprint_bytes": model.get_memory_footprint(),
                   "source_dataset_sha256": digest, "identity": identity}
    existing_environment = directory / "environment.json"
    if existing_environment.exists():
        old = json.loads(existing_environment.read_text(encoding="utf-8"))
        if old["identity"] != identity or old["tokenizer_bos"] != bos:
            raise ValueError("Environment changed across resumed runs")
        environment["weights"] = old.get("weights")
    elif args.skip_weight_serialization:
        environment["weights"] = None
    else:
        environment["weights"] = saved_weight_metrics(model)
    atomic_json(existing_environment, environment)

    # Warm-up runs outside all timed chunks.
    warm_ids = tokenizer.encode(rows[0]["sentence_good"], add_special_tokens=False)
    score_sentence(warm_ids, model, bos, torch)
    torch.cuda.synchronize()
    selected_pending = pending[:args.max_chunks]
    for index, part in selected_pending:
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        scored = []
        tokens_processed = 0
        with PeakRSS() as rss:
            started = time.perf_counter()
            for row in part:
                good_ids = tokenizer.encode(row["sentence_good"], add_special_tokens=False)
                bad_ids = tokenizer.encode(row["sentence_bad"], add_special_tokens=False)
                good = score_sentence(good_ids, model, bos, torch)
                bad = score_sentence(bad_ids, model, bos, torch)
                tokens_processed += len(good_ids) + len(bad_ids)
                mean_margin = good["mean_logp"] - bad["mean_logp"]
                total_margin = good["total_logp"] - bad["total_logp"]
                scored.append({"pair_id": row["pair_id"], "category": row["category"],
                               "dataset_subset": "previous_four" if row["in_previous_four"] else "new_twelve",
                               "cluster_key": repr(cluster_key(row)), "critical_region": row["critical_region"],
                               "good": good, "bad": bad,
                               "mean_margin": mean_margin, "total_margin": total_margin,
                               "mean_correct": mean_margin > 0, "total_correct": total_margin > 0,
                               "mean_tie": mean_margin == 0, "total_tie": total_margin == 0})
            torch.cuda.synchronize()
            seconds = time.perf_counter() - started
        metrics = {"chunk_index": index, "precision": args.precision,
                   "scoring_seconds": seconds, "pairs": len(part), "sentences": 2 * len(part),
                   "tokens": tokens_processed, "batch_size_sentences": 1,
                   "peak_gpu_allocated_bytes": torch.cuda.max_memory_allocated(),
                   "peak_gpu_reserved_bytes": torch.cuda.max_memory_reserved(),
                   "peak_cpu_rss_bytes": rss.peak,
                   "gpu": torch.cuda.get_device_name(0)}
        atomic_json(directory / f"chunk_{index:04d}.json",
                    {"identity": identity, "chunk_index": index, "rows": scored, "metrics": metrics})
        print(f"Saved chunk {index+1}/{len(parts)} ({len(part)} pairs)", flush=True)


if __name__ == "__main__":
    main()
