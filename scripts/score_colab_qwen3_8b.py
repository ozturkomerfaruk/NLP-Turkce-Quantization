#!/usr/bin/env python3
"""Score 16 TurBLiMP categories with Qwen3-8B-Base on one CUDA GPU.

Each completed 50-pair chunk is saved atomically. Repeating a command verifies
and skips matching chunks, so an interrupted Colab runtime can resume.
"""

import argparse
import importlib.metadata
import json
import math
import os
import time
from pathlib import Path

from score_main import ROOT, read_jsonl, sha256, token_hash

MODEL = "Qwen/Qwen3-8B-Base"
REVISION = "49e3418fbbbca6ecbdf9608b4d22e5a407081db4"
DATA = ROOT / "data/full_16/turblimp_16.jsonl"
MANIFEST = ROOT / "data/full_16/manifest.json"
METHOD = "bos_context_no_eos_mean_total_float32_cuda_v1"
CHUNK = 50


def dataset():
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    digest = sha256(DATA)
    if digest != manifest["dataset"]["sha256"]:
        raise ValueError("The 16-category dataset differs from its manifest")
    rows = read_jsonl(DATA)
    if len(rows) != manifest["dataset"]["count"] or len(manifest["category_counts"]) != 16:
        raise ValueError("The 16-category dataset is incomplete")
    return rows, digest


def selected(rows, mode):
    if mode == "full":
        return rows
    counts = {}
    sample = []
    for row in rows:
        category = row["category"]
        if counts.get(category, 0) < 2:
            sample.append(row)
            counts[category] = counts.get(category, 0) + 1
    if len(sample) != 32:
        raise ValueError("Smoke run must include two pairs from each category")
    return sample


def score_sentence(sentence, model, tokenizer, bos, torch):
    sentence_ids = tokenizer.encode(sentence, add_special_tokens=False)
    if not sentence_ids or bos in sentence_ids:
        raise ValueError("Empty sentence or unexpected BOS token")
    input_ids = torch.tensor([[bos] + sentence_ids[:-1]], dtype=torch.long, device="cuda")
    targets = torch.tensor(sentence_ids, dtype=torch.long, device="cuda").view(1, -1, 1)
    with torch.inference_mode():
        logits = model(input_ids).logits.float()
        selected_logp = torch.log_softmax(logits, dim=-1).gather(-1, targets).squeeze(-1)
        total = float(selected_logp.sum(dtype=torch.float32).item())
    if not math.isfinite(total):
        raise ValueError("Nonfinite sentence score")
    return {
        "total_logp": total,
        "mean_logp": total / len(sentence_ids),
        "n_tokens": len(sentence_ids),
        "token_ids_sha256": token_hash(sentence_ids),
    }


def check_chunk(path, expected, identity):
    if not path.exists():
        return False
    record = json.loads(path.read_text(encoding="utf-8"))
    if record.get("identity") != identity or [r.get("pair_id") for r in record.get("rows", [])] != [r["pair_id"] for r in expected]:
        raise ValueError(f"Checkpoint does not match current experiment: {path}")
    if len(record["rows"]) != len(expected):
        raise ValueError(f"Incomplete checkpoint: {path}")
    return True


def save_chunk(path, record):
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(record, stream, ensure_ascii=False, sort_keys=True)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--precision", required=True, choices=("bf16", "nf4"))
    parser.add_argument("--mode", required=True, choices=("smoke", "full"))
    parser.add_argument("--max-chunks", type=int, default=1)
    parser.add_argument("--output", type=Path, required=True, help="Persistent output directory, preferably on Google Drive")
    args = parser.parse_args()
    if args.max_chunks < 1:
        parser.error("--max-chunks must be positive")

    rows, digest = dataset()
    rows = selected(rows, args.mode)
    outdir = args.output / args.mode / args.precision
    outdir.mkdir(parents=True, exist_ok=True)
    identity = {
        "model": MODEL, "revision": REVISION, "precision": args.precision,
        "quantization": "bitsandbytes-nf4-double-quant-bf16-compute" if args.precision == "nf4" else "none",
        "method": METHOD, "dataset_sha256": digest,
        "code_sha256": sha256(Path(__file__)),
    }
    parts = [rows[i:i + CHUNK] for i in range(0, len(rows), CHUNK)]
    pending = [(i, part) for i, part in enumerate(parts) if not check_chunk(outdir / f"chunk_{i:04d}.json", part, identity)]
    print(f"{args.mode}/{args.precision}: {len(parts) - len(pending)}/{len(parts)} chunks complete", flush=True)
    if not pending:
        return
    if args.mode == "full":
        smoke = selected(dataset()[0], "smoke")
        smoke_identity = {**identity}
        if not check_chunk(args.output / "smoke" / args.precision / "chunk_0000.json", smoke, smoke_identity):
            raise ValueError("Complete the smoke run for this precision first")

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("This experiment requires a CUDA GPU with BF16 support; select A100 or a compatible GPU")
    print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    load_options = {"revision": REVISION, "torch_dtype": torch.bfloat16, "device_map": {"": 0}, "low_cpu_mem_usage": True}
    if args.precision == "nf4":
        load_options["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16,
        )
    started = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(MODEL, **load_options).eval()
    load_seconds = time.perf_counter() - started
    bos = model.config.bos_token_id
    if bos != 151643 or model.config.eos_token_id != bos:
        raise ValueError("Unexpected Qwen3 BOS/EOS context; review the scoring protocol")
    print(f"Loaded in {load_seconds:.1f}s; BOS={bos}; method={METHOD}", flush=True)

    for index, part in pending[:args.max_chunks]:
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        scored = []
        for row in part:
            good = score_sentence(row["sentence_good"], model, tokenizer, bos, torch)
            bad = score_sentence(row["sentence_bad"], model, tokenizer, bos, torch)
            mean_diff = good["mean_logp"] - bad["mean_logp"]
            total_diff = good["total_logp"] - bad["total_logp"]
            scored.append({
                "pair_id": row["pair_id"], "category": row["category"],
                "good": good, "bad": bad,
                "mean_logp_diff": mean_diff, "total_logp_diff": total_diff,
                "mean_correct": mean_diff > 0, "total_correct": total_diff > 0,
                "mean_tie": mean_diff == 0, "total_tie": total_diff == 0,
            })
        record = {
            "identity": identity, "chunk_index": index, "rows": scored,
            "metrics": {
                "seconds": time.perf_counter() - started,
                "gpu_peak_bytes": torch.cuda.max_memory_allocated(),
                "gpu_name": torch.cuda.get_device_name(0),
                "torch": torch.__version__,
                "transformers": __import__("transformers").__version__,
                "bitsandbytes": importlib.metadata.version("bitsandbytes") if args.precision == "nf4" else None,
            },
        }
        save_chunk(outdir / f"chunk_{index:04d}.json", record)
        print(f"Saved chunk {index + 1}/{len(parts)} ({len(part)} pairs)", flush=True)


if __name__ == "__main__":
    main()
