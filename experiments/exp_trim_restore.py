"""Trim + KD-restore experiment: baseline -> trim -> restore, with PPL / agreement metrics."""

import argparse
import copy
import json
import os
import sys
import time
from datetime import datetime

import torch
from torch.utils.data import IterableDataset
from transformers import AutoModelForCausalLM, TrainerCallback, AutoTokenizer, LlamaConfig, LlamaForCausalLM, TrainingArguments

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from retentionengine.adapters.engine import RetentionEngine, RetentionEngineConfig  # noqa: E402
from retentionengine.utils.adapter import DistillationTrainer  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
N_HELDOUT_DOCS = 20


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen3-1.7B")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--teacher-device", default=None, help="default: same as --device")
    p.add_argument("--eval-every", type=int, default=0, help="quick eval every N optimizer steps (0=off)")
    p.add_argument("--layers-remove", type=int, default=4)
    p.add_argument("--steps", type=int, default=500)
    p.add_argument("--seq-len", type=int, default=1024)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--output-dir", default=os.path.join(HERE, "results", "run"))
    p.add_argument("--smoke", action="store_true", help="tiny random Llama on CPU, 10 steps, tiny eval")
    return p.parse_args()


@torch.no_grad()
def sliding_ppl(model, ids, device, seq=1024, stride=512):
    """Standard HF sliding-window perplexity over a 1D id tensor."""
    model.eval()
    n = ids.numel()
    nll, cnt, prev_end = 0.0, 0, 0
    for begin in range(0, n, stride):
        end = min(begin + seq, n)
        trg = end - prev_end
        x = ids[begin:end].unsqueeze(0).to(device)
        labels = x.clone()
        labels[:, :-trg] = -100
        loss = model(input_ids=x, labels=labels).loss
        k = (labels[:, 1:] != -100).sum().item()
        nll += loss.float().item() * k
        cnt += k
        prev_end = end
        if end == n:
            break
    return float(torch.exp(torch.tensor(nll / cnt)))


@torch.no_grad()
def agreement(student, teacher, docs, device, teacher_device=None):
    """Next-token top-1 agreement between student and teacher over held-out docs."""
    teacher_device = teacher_device or device
    student.eval(); teacher.eval()
    same = total = 0
    for d in docs:
        x = d.unsqueeze(0)
        s = student(input_ids=x.to(device)).logits.argmax(-1)
        t = teacher(input_ids=x.to(teacher_device)).logits.argmax(-1).to(s.device)
        same += (s == t).sum().item()
        total += s.numel()
    return same / total


def evaluate(student, teacher, wiki_ids, docs, device, seq, teacher_device=None):
    return {"ppl": sliding_ppl(student, wiki_ids, device, seq=seq, stride=seq // 2),
            "agreement": agreement(student, teacher, docs, device, teacher_device)}


QUICK_WINDOWS, QUICK_DOCS = 20, 5


class QuickEvalCallback(TrainerCallback):
    """Every N optimizer steps: PPL on a fixed small wikitext slice + agreement on a few held-out docs."""

    def __init__(self, every, student, teacher, wiki_ids, docs, device, teacher_device, seq, metrics, out_path):
        self.every, self.student, self.teacher = every, student, teacher
        self.device, self.teacher_device, self.seq = device, teacher_device, seq
        self.wiki = wiki_ids[: (QUICK_WINDOWS - 1) * (seq // 2) + seq]
        self.docs, self.metrics, self.out_path = docs[:QUICK_DOCS], metrics, out_path

    def on_step_end(self, args, state, control, **kwargs):
        if self.every and state.global_step % self.every == 0:
            t = time.time()
            ppl = sliding_ppl(self.student, self.wiki, self.device, seq=self.seq, stride=self.seq // 2)
            agr = agreement(self.student, self.teacher, self.docs, self.device, self.teacher_device)
            self.student.train()
            self.metrics["curve"].append({"step": state.global_step, "ppl_quick": ppl, "agreement_quick": agr})
            print(f"quick-eval step {state.global_step}: ppl {ppl:.2f} agree {agr:.3f} ({time.time()-t:.1f}s)", flush=True)
            with open(self.out_path, "w") as f:
                json.dump(self.metrics, f, indent=2)


class PackedStream(IterableDataset):
    """Packs a token-id iterator into fixed seq_len blocks; labels = input_ids."""

    def __init__(self, token_iter_fn, seq_len):
        self.fn, self.seq_len = token_iter_fn, seq_len

    def __iter__(self):
        buf = []
        for ids in self.fn():
            buf.extend(ids)
            while len(buf) >= self.seq_len:
                blk, buf = buf[: self.seq_len], buf[self.seq_len:]
                yield {"input_ids": blk, "labels": list(blk)}


def build_real_data(tok, args):
    from datasets import load_dataset

    wt = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    wiki_ids = tok("\n\n".join(wt["text"]), return_tensors="pt").input_ids[0]

    def fw():
        return load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)

    docs = []
    for ex in fw().take(N_HELDOUT_DOCS):
        docs.append(tok(ex["text"], return_tensors="pt", truncation=True, max_length=args.seq_len).input_ids[0])

    def train_iter():
        # skip held-out docs so eval docs are never trained on
        for ex in fw().skip(N_HELDOUT_DOCS):
            yield tok(ex["text"] + tok.eos_token)["input_ids"]

    return wiki_ids, docs, PackedStream(train_iter, args.seq_len)


def build_smoke_data(vocab, args):
    g = torch.Generator().manual_seed(0)
    wiki_ids = torch.randint(0, vocab, (600,), generator=g)
    docs = [torch.randint(0, vocab, (64,), generator=g) for _ in range(4)]

    def train_iter():
        gg = torch.Generator().manual_seed(1)
        while True:
            yield torch.randint(0, vocab, (200,), generator=gg).tolist()

    return wiki_ids, docs, PackedStream(train_iter, args.seq_len)


def main():
    args = parse_args()
    t0 = time.time()
    if args.smoke:
        args.device, args.steps, args.seq_len, args.layers_remove = "cpu", 10, 64, 2
        args.output_dir = os.path.join(HERE, "results", "smoke")
        dtype = torch.float32
    else:
        dtype = torch.bfloat16
        if not torch.cuda.is_available():
            sys.exit("ERROR: CUDA is not available; this experiment needs a GPU (use --smoke for CPU logic test).")
        dev = torch.device(args.device)
        free, tot = torch.cuda.mem_get_info(dev)
        print(f"GPU {args.device}: {torch.cuda.get_device_name(dev)} | free {free/2**30:.1f} / {tot/2**30:.1f} GiB", flush=True)
    device = torch.device(args.device)
    tdev = torch.device(args.teacher_device) if args.teacher_device and not args.smoke else device
    if args.smoke and args.teacher_device:
        tdev = torch.device(args.teacher_device)
    os.makedirs(args.output_dir, exist_ok=True)

    if args.smoke:
        cfg = LlamaConfig(vocab_size=256, hidden_size=64, intermediate_size=128, num_hidden_layers=6,
                          num_attention_heads=4, num_key_value_heads=4, max_position_embeddings=128, initializer_range=0.3)
        torch.manual_seed(0)
        teacher = LlamaForCausalLM(cfg).to(dtype)
        tok = None
        wiki_ids, docs, train_ds = build_smoke_data(cfg.vocab_size, args)
    else:
        tok = AutoTokenizer.from_pretrained(args.model)
        teacher = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype).to(tdev)
        wiki_ids, docs, train_ds = build_real_data(tok, args)
    teacher.eval().requires_grad_(False)
    teacher.to(tdev)

    metrics = {"config": vars(args).copy(), "model_dtype": str(dtype)}
    metrics["baseline"] = evaluate(teacher, teacher, wiki_ids, docs, tdev, args.seq_len)
    print("baseline", metrics["baseline"], flush=True)

    student = copy.deepcopy(teacher).to(device)
    engine = RetentionEngine(student, RetentionEngineConfig(layers_to_remove=args.layers_remove))
    student = engine.model
    student.requires_grad_(True)  # deepcopy of the frozen teacher inherits requires_grad=False
    metrics["removed_layer_indices"] = engine.config.removed_layer_indices
    metrics["size"] = engine.get_model_size_info()
    metrics["trimmed"] = evaluate(student, teacher, wiki_ids, docs, device, args.seq_len, tdev)
    print("trimmed", metrics["trimmed"], flush=True)

    student.config.use_cache = False
    targs = TrainingArguments(
        output_dir=os.path.join(args.output_dir, "_trainer"),
        max_steps=args.steps, per_device_train_batch_size=1, gradient_accumulation_steps=8,
        learning_rate=args.lr, lr_scheduler_type="cosine", bf16=not args.smoke, use_cpu=args.smoke,
        gradient_checkpointing=True, logging_steps=1 if args.smoke else 25, save_strategy="no",
        report_to="none", eval_strategy="no", dataloader_num_workers=0,
    )
    trainer = DistillationTrainer(model=student, teacher_model=teacher, args=targs, train_dataset=train_ds,
                                  alpha=1.0, temperature=2.0)
    metrics["curve"] = []
    if args.eval_every > 0:
        trainer.add_callback(QuickEvalCallback(args.eval_every, student, teacher, wiki_ids, docs, device, tdev,
                                               args.seq_len, metrics, os.path.join(args.output_dir, "metrics.json")))
    t1 = time.time()
    trainer.train()
    metrics["train_seconds"] = time.time() - t1
    metrics["train_log"] = [h for h in trainer.state.log_history if "loss" in h]

    student.config.use_cache = True
    metrics["restored"] = evaluate(student, teacher, wiki_ids, docs, device, args.seq_len, tdev)
    print("restored", metrics["restored"], flush=True)

    engine.save_pretrained(args.output_dir)
    if tok is not None:
        tok.save_pretrained(args.output_dir)
    metrics["wall_clock_seconds"] = time.time() - t0
    with open(os.path.join(args.output_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    b, tr, r = metrics["baseline"], metrics["trimmed"], metrics["restored"]
    line = (f"- {datetime.now():%Y-%m-%d %H:%M} | {'smoke' if args.smoke else args.model} | -{args.layers_remove} layers | "
            f"{args.steps} steps | PPL base {b['ppl']:.2f} / trim {tr['ppl']:.2f} / restored {r['ppl']:.2f} | "
            f"agree trim {tr['agreement']:.3f} / restored {r['agreement']:.3f} | {metrics['wall_clock_seconds']/60:.1f} min | {args.output_dir}\n")
    with open(os.path.join(HERE, "results", "LOG.md"), "a") as f:
        f.write(line)
    print(line, flush=True)


if __name__ == "__main__":
    main()
