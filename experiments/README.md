# Experiments: layer trimming + restoration distillation

Empirical validation of the PR's pipeline: trim a contiguous block of deep
layers from a pretrained model, then restore it by distilling the original
(teacher) into the trimmed model (student).

## Scripts

- `exp_trim_restore.py` — full pipeline: baseline eval → trim → eval → KD
  restore → eval. Metrics: WikiText-2 sliding-window perplexity (seq 1024,
  stride 512) and teacher/student next-token top-1 agreement on held-out
  FineWeb-Edu docs. KD data: FineWeb-Edu `sample-10BT` (streamed, packed to
  seq 1024, held-out docs skipped), `alpha=1.0`, `T=2.0`, batch 1 × GA 8,
  lr 1e-5 cosine, bf16, gradient checkpointing. `--smoke` runs a tiny random
  Llama on CPU; `--teacher-device` puts the teacher on a second GPU;
  `--eval-every N` records a recovery curve.
- `eval_downstream.py` — lm-eval-harness comparison of baseline vs. trimmed
  vs. restored on hellaswag / arc / piqa / winogrande / mmlu.

Per-run artifacts live in `results/<run>/` (checkpoints are not committed;
`metrics.json` and `results/LOG.md` are).

## Results

### Qwen3-8B, remove 4 layers (idx 31–34 of 36; 8.19B → 7.42B), 3000 KD steps

| stage | WikiText-2 PPL | teacher agreement |
|---|---|---|
| baseline | 9.30 | 1.000 |
| trimmed | 50.29 | 0.513 |
| restored | **21.20** | **0.752** |

Recovery curve (quick eval every 250 steps): most of the recovery happens in
the first 250 steps (PPL 50 → 26), then a slow decline to a plateau of ~22.5
from ~step 1750. Training loss 2.27 → 0.92, no divergence; 2× H200
(student cuda:0, teacher cuda:1), 3.8 h wall clock.

Reading: KD alone recovers most of the damage but not to baseline — the
remaining gap (21.2 vs 9.3) persists after the curve has flattened, i.e. it
looks like lost capacity rather than under-training. This is the baseline
that stage 2 (attaching a Titans-style memory module in place of the removed
layers) needs to beat.

### Downstream (lm-eval-harness, 0-shot, acc_norm where defined)

Same three models as above; `eval_downstream.py`, batch 32, one H200 (~25 min).

| task | baseline | trimmed | restored |
|---|---|---|---|
| hellaswag | 0.7497 | 0.5145 | 0.6586 |
| arc_easy | 0.8081 | 0.5434 | 0.7319 |
| arc_challenge | 0.5648 | 0.3746 | 0.4787 |
| piqa | 0.7748 | 0.6632 | 0.7323 |
| winogrande | 0.6772 | 0.6298 | 0.6811 |
| mmlu | 0.7299 | 0.7299 | 0.7240 |

- The damage is task-dependent: completion-style tasks drop hard (hellaswag
  −23.5 pt, arc_easy −26.5 pt) while MMLU is essentially untouched by
  removing layers 31–34 (0.7299 → 0.7299 is an aggregate coincidence — 55 of
  61 subtasks move, in both directions — but the net effect is ~0), which is
  consistent with factual-knowledge probes relying on earlier/mid layers.
- KD restores 55–71% of each drop (arc_easy 71%, piqa/hellaswag ~62%,
  arc_challenge 55%) and winogrande fully, mirroring the PPL picture:
  most but not all of the capability comes back.

### Shakedown: Qwen3-1.7B, remove 4 layers, 500 KD steps

PPL 15.93 → 109.52 → 43.18, agreement 0.433 → 0.657 (24.4 min).

See `results/LOG.md` for the run log.
