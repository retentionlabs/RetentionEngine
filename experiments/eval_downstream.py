"""Downstream evaluation (lm-eval-harness) of baseline vs. trimmed vs. KD-restored models."""

import argparse
import gc
import json
import os
import sys
import time
from datetime import datetime

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from retentionengine.adapters.engine import RetentionEngine, RetentionEngineConfig  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_TASKS = ["hellaswag", "arc_easy", "arc_challenge", "piqa", "winogrande", "mmlu"]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--base-model", default="Qwen/Qwen3-8B")
    p.add_argument("--restored-dir", default=os.path.join(HERE, "results", "main-qwen3-8b-r4-s3000"))
    p.add_argument("--layers-remove", type=int, default=4, help="trim applied to the base model for the 'trimmed' variant")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--tasks", nargs="+", default=DEFAULT_TASKS)
    p.add_argument("--batch-size", default="16")
    p.add_argument("--limit", type=int, default=None, help="examples per task (smoke runs)")
    p.add_argument("--variants", nargs="+", default=["baseline", "trimmed", "restored"])
    p.add_argument("--output-dir", default=os.path.join(HERE, "results", "downstream-qwen3-8b"))
    return p.parse_args()


def load_variant(name, args, dtype=torch.bfloat16):
    if name == "baseline":
        return AutoModelForCausalLM.from_pretrained(args.base_model, torch_dtype=dtype).to(args.device)
    if name == "trimmed":
        model = AutoModelForCausalLM.from_pretrained(args.base_model, torch_dtype=dtype).to(args.device)
        engine = RetentionEngine(model, RetentionEngineConfig(layers_to_remove=args.layers_remove))
        return engine.model
    if name == "restored":
        return AutoModelForCausalLM.from_pretrained(args.restored_dir, torch_dtype=dtype).to(args.device)
    raise ValueError(f"unknown variant {name}")


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    import lm_eval
    from lm_eval.models.huggingface import HFLM

    tok = AutoTokenizer.from_pretrained(args.base_model)
    summary = {"config": vars(args).copy(), "results": {}}
    out_path = os.path.join(args.output_dir, "downstream.json")

    for variant in args.variants:
        t0 = time.time()
        print(f"=== {variant}: loading ===", flush=True)
        model = load_variant(variant, args)
        model.eval().requires_grad_(False)
        lm = HFLM(pretrained=model, tokenizer=tok, batch_size=args.batch_size, device=args.device)
        res = lm_eval.simple_evaluate(model=lm, tasks=args.tasks, limit=args.limit)
        with open(os.path.join(args.output_dir, f"{variant}_full.json"), "w") as f:
            json.dump(res["results"], f, indent=2, default=str)
        # keep one headline accuracy per task (acc_norm when present, else acc)
        summary["results"][variant] = {
            task: round(float(r.get("acc_norm,none", r.get("acc,none"))), 4)
            for task, r in res["results"].items()
            if r.get("acc_norm,none") is not None or r.get("acc,none") is not None
        }
        summary["results"][variant]["_seconds"] = round(time.time() - t0, 1)
        print(f"=== {variant}: {summary['results'][variant]} ===", flush=True)
        with open(out_path, "w") as f:
            json.dump(summary, f, indent=2)
        del lm, model
        gc.collect()
        torch.cuda.empty_cache()

    # markdown table over the headline tasks (groups like mmlu appear as their own row key)
    tasks = [t for t in args.tasks if any(t in summary["results"][v] for v in args.variants)]
    lines = ["| task | " + " | ".join(args.variants) + " |", "|---|" + "---|" * len(args.variants)]
    for t in tasks:
        lines.append(f"| {t} | " + " | ".join(f"{summary['results'][v].get(t, float('nan')):.4f}" for v in args.variants) + " |")
    table = "\n".join(lines)
    summary["table"] = table
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(table, flush=True)

    stamp = f"- {datetime.now():%Y-%m-%d %H:%M} | downstream {args.base_model} vs trim/restore | tasks {','.join(args.tasks)} | limit {args.limit} | {args.output_dir}\n"
    with open(os.path.join(HERE, "results", "LOG.md"), "a") as f:
        f.write(stamp)
    print(stamp, flush=True)


if __name__ == "__main__":
    main()
