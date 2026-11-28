# AlpaGasus × d1 (System One Sample Pruning)

Data-curation experiment reproducing the **AlpaGasus** (Chen et al., ICLR 2024) instruction-filtering loop on Alpaca-52k, replacing generative LLM scoring (ChatGPT 0–5 ratings) with **Liquid AI `d1`** (a 3B System One decision model) and **stack-rank batch pruning**.

The numbers in this README are from `d1` via Ollama `/v1/systemone`. The Python package is still named `alpagasus_jev` because the same client can call a TypeSafe JEV decisions endpoint; that backend was not used for the Alpaca-52k run.

---

## Method

### 1. Motivation: Decision Models vs. Generative Judges for Filtering

AlpaGasus showed that fine-tuning on a small, quality-filtered subset of Alpaca can outperform training on all 52,002 examples. Scoring an entire corpus with a generative LLM, however, pays for output tokens (and, on reasoning models, hidden chain-of-thought) on every candidate example.

`d1` takes a structured `state` and a typed question and returns a calibrated probability directly, without generating prose. The Alpaca-52k run asked one binary `noul` question per example, mirroring AlpaGasus's accuracy axis (`prompts/jev_accuracy_noul.json`):

- **State**: `{instruction, input, response}`
- **Question (`noul`)**: *"Is this AI assistant response high-quality with respect to accuracy for the given instruction and input?"*
- **Criteria**:
  - `true`: correctly and completely addresses the instruction and input; accurate, on-topic, useful for instruction fine-tuning.
  - `false`: inaccurate, irrelevant, incomplete, contradictory, or otherwise low quality.
- **Output**: continuous probability $p \in [0, 1]$ (`noul`).

### 2. Stack-Rank Batch Pruning

Rather than choosing a global probability cutoff $\tau$ (which is sensitive to score calibration and skew), we prune locally inside fixed-size batches:

1. Deterministically shuffle Alpaca-52k (`tatsu-lab/alpaca`, $N = 52{,}002$, `seed = 42`) and partition into **813 batches of 64** (final batch size 2).
2. Score every example **once** with Liquid AI `d1` (3B decision model via Ollama `/v1/systemone`), sharded across 40 parallel Modal T4 GPU containers (`modal_apps/curate.py`).
3. Within each batch of 64, sort by descending `noul` probability (deterministic tie-break on index), keep the top-$k$, and discard the remaining $64 - k$.

Scoring once lets us materialize multiple retention ratios from the same `scored.jsonl` without re-scoring:

| Split | Code name | Keep / 64 | Retained | Kept % | Mean $p$ (kept) | Mean $p$ (discarded) |
|---|---|---:|---:|---:|---:|---:|
| **Keep-8** | `set1_keep8` | 8 | 6,500 | 12.5% | 0.977 | 0.822 |
| **Keep-10** | `set2_keep10` | 10 | 8,125 | 15.6% | 0.975 | 0.816 |
| **Keep-16** | `set3_keep16` | 16 | 13,000 | 25.0% | 0.970 | 0.798 |
| **Keep-32** | `set4_keep32` | 32 | 26,001 | 50.0% | 0.953 | 0.729 |
| **Full Alpaca** | `alpaca_full_52k` | 64 | 52,002 | 100.0% | — | — |
| **AlpaGasus-9k** | `alpagasus_9k` | — | 9,229 | 17.7% | — | — |

*(Note: `AlpaGasus-9k` is the reference `mlabonne/alpagasus` GPT-scored subset.)*

### 3. Controlled SFT Recipe

All fine-tunes share the exact same hyperparameters (`src/alpagasus_jev/sft_recipe.py`) on Modal A100-80GB GPUs, logged to W&B (`alpagasus-jev-sft`). Only the training split changes:

- **Base model**: `NousResearch/Llama-2-7b-hf` (ungated Llama-2-7B mirror)
- **Adapter**: LoRA ($r = 16$, $\alpha = 32$, dropout $0.05$, target modules `q_proj, k_proj, v_proj, o_proj`)
- **Schedule**: 3 epochs, learning rate `3e-4`, warmup ratio `0.03`, effective batch size 32 (`per_device=2`, `grad_accum=16`), `bf16=True`, `max_seq_length=512`, `weight_decay=0.0`

### 4. Evaluation Protocol

- **Decoding**: greedy generation (`temperature=0.0`, `max_new_tokens=512`) cached once per model adapter.
- **Judge**: OpenAI `gpt-4o` pairwise comparison with **position swapping**—every prompt is judged as `(A, B)` and `(B, A)`; disagreements after swapping resolve to `TIE`.
- **Metric**: AlpaGasus winning score:
  $$\text{Winning Score}(A) = \frac{W_A - L_A}{N} + 1$$
  where $> 1.0$ means $A$ beats $B$ and $1.0$ is parity.
- **Test suites**:
  1. **Vicuna + MT-Bench slices ($N = 160$)**: full FastChat Vicuna-80 (80) plus partitioned MT-Bench first turns (`koala`=27, `self-instruct`=27, `wizardlm`=26). For the Keep-10 / Keep-32 / Full matrix we ran **$k = 4$ judge passes** (Run 1 at $T=0.0$; Runs 2–4 in parallel at $T=0.7$ on the cached generations) to measure judge variance.
  2. **AlpaGasus paper free-form suites ($N = 398$)**: full original **Koala-180** (180) and **WizardLM-218** (218) from Table 1 of Chen et al. (2024), judged at $T=0.0$.

```text
Alpaca-52k (52,002)
   │  shuffle (seed=42) → 813 batches of 64
   ▼
d1 Decision Model (/v1/systemone, 40× Modal T4 shards)
   │  noul probability p ∈ [0, 1] per example
   ▼
Batch stack-rank → Keep-8 / Keep-10 / Keep-16 / Keep-32
   │
   ▼
Controlled Llama-2-7B LoRA SFT (A100-80GB, identical recipe)
   │
   ▼
Greedy generation → Position-swapped gpt-4o pairwise judge
```

---

## Experimental Results

### Training Runs Summary

| Model | Dataset | Examples | Train Loss | Token Acc | Runtime (A100-80GB) |
|---|---|---:|---:|---:|---:|
| **Keep-10** (`sft-set2-keep10`) | `d1` top-10 / 64 | 8,125 | 0.552 | 0.869 | ~1.1 h |
| **AlpaGasus-9k** (`sft-alpagasus-9k`) | `mlabonne/alpagasus` | 9,229 | 0.780 | 0.799 | ~1.2 h |
| **Keep-32** (`sft-set4-keep32`) | `d1` top-32 / 64 | 26,001 | 0.655 | 0.839 | ~3.7 h |
| **Full Alpaca** (`sft-alpaca-full-52k`) | Unfiltered Alpaca | 52,002 | 0.720 | 0.824 | ~4.0 h |

---

### 1. Keep-10 vs. AlpaGasus-9k (Vicuna-80 + MT-Bench slices, $N = 160$)

Report: [`reports/set2_keep10_vs_alpagasus9k/SUMMARY.md`](reports/set2_keep10_vs_alpagasus9k/SUMMARY.md)

| Suite | $N$ | Keep-10 Wins | AlpaGasus-9k Wins | Ties | Keep-10 Score | AlpaGasus-9k Score |
|---|---:|---:|---:|---:|---:|---:|
| `vicuna` | 80 | 31 | 25 | 24 | **1.075** | 0.925 |
| `koala` (MT-Bench) | 27 | 11 | 8 | 8 | **1.111** | 0.889 |
| `self-instruct` (MT-Bench) | 27 | 7 | 8 | 12 | 0.963 | **1.037** |
| `wizardlm` (MT-Bench) | 26 | 8 | 9 | 9 | 0.962 | **1.038** |
| **Aggregate** | **160** | **57** | **50** | **53** | **1.044** | **0.956** |

`d1` Keep-10 (8.1k examples) outperforms the GPT-filtered AlpaGasus-9k set (9.2k examples) on the 160-prompt suite (**1.044 vs. 0.956**).

---

### 2. Keep-32 vs. Keep-10 vs. Full Alpaca — Averaged over $k = 4$ Judge Runs ($N = 160$)

Report: [`reports/rejudge_runs/aggregate_k4.md`](reports/rejudge_runs/aggregate_k4.md) · One-pager: [`reports/aggregate_judge_k4.pdf`](reports/aggregate_judge_k4.pdf)

| Comparison ($A$ vs. $B$) | Score $A$ (mean ± std) | Score $B$ (mean ± std) | Mean Wins $A$–$B$–$T$ | Leader |
|---|---:|---:|---:|---|
| **Keep-32 (26k) vs. Full Alpaca (52k)** | **1.080 ± 0.016** | 0.920 ± 0.016 | 59.8 – 47.0 – 53.2 | **Keep-32** (4/4 runs) |
| **Keep-10 (8.1k) vs. Full Alpaca (52k)** | 0.981 ± 0.015 | **1.019 ± 0.015** | 51.8 – 54.8 – 53.5 | Full (slight) |
| **Keep-10 (8.1k) vs. Keep-32 (26k)** | 0.998 ± 0.021 | 1.002 ± 0.021 | 51.0 – 51.2 – 57.8 | ~Tie |

Per-run winning scores for model $A$:

| Comparison | Run 1 ($T=0$) | Run 2 ($T=0.7$) | Run 3 ($T=0.7$) | Run 4 ($T=0.7$) |
|---|---:|---:|---:|---:|
| Keep-32 vs. Full Alpaca | 1.0625 | 1.0750 | 1.0813 | 1.1000 |
| Keep-10 vs. Full Alpaca | 0.9812 | 0.9625 | 1.0000 | 0.9812 |
| Keep-10 vs. Keep-32 | 0.9750 | 1.0188 | 0.9875 | 1.0125 |

---

### 3. Original AlpaGasus Paper Suites — Koala-180 + WizardLM-218 ($N = 398$)

Report: [`reports/paper_suites_pairwise_overview/SUMMARY.md`](reports/paper_suites_pairwise_overview/SUMMARY.md)

| Comparison ($A$ vs. $B$) | Aggregate Wins $A$–$B$–$T$ | Aggregate Score $A$ / $B$ | Koala-180 Score $A$ | WizardLM-218 Score $A$ | Leader |
|---|---:|---:|---:|---:|---|
| **Keep-32 (26k) vs. Full Alpaca (52k)** | **136** – 122 – 140 | **1.035** / 0.965 | 0.994 | **1.069** | **Keep-32** |
| **Keep-10 (8.1k) vs. Full Alpaca (52k)** | **135** – 126 – 137 | **1.023** / 0.977 | 0.961 | **1.073** | **Keep-10** |
| **Keep-10 (8.1k) vs. Keep-32 (26k)** | 126 – **133** – 139 | 0.982 / **1.018** | 0.961 | 1.000 | **Keep-32** |

---

### Key Findings

1. **Mild `d1` curation (Keep-32, 50% of data) is the strongest model across every test group**: it beats Full Alpaca consistently on Vicuna + MT-Bench (**1.080 ± 0.016**, 4/4 runs) and on the full AlpaGasus paper suites (**1.035** on Koala-180 + WizardLM-218), while beating or tying Keep-10.
2. **Aggressive curation (Keep-10, 15.6% of data) beats AlpaGasus-9k and beats Full on the paper suites**, though on the 160-prompt Vicuna + MT-Bench mix it sits just below Full (**0.981 ± 0.015**). This points to a coverage vs. noise sweet spot: filtering out the bottom half removes low-utility samples without starving rarer instruction types.
3. **Strongest gains appear on WizardLM-218**: both Keep-32 (**1.069**) and Keep-10 (**1.073**) clearly outperform Full Alpaca on WizardLM, while Koala-180 is closer to parity.

---

### Filtering Cost Comparison (Alpaca-52k, ~8.2–10.7M input tokens)

Alpaca-52k averages ~157 `cl100k` tokens per scoring request (state + `noul` rubric), or ~8.2M total input tokens (~10.7M at 4 chars/token). Decision endpoints bill **input tokens only** (output is free):

| Filtering approach | Rate / Hardware | Est. cost for 52k | Notes |
|---|---|---:|---|
| **Liquid `d1` API (OpenRouter)** | $0.02 / 1M input | **~$0.16 – $0.25** | Zero output tokens |
| **TypeSafe JEV API (`jev-1.13/1.14`)** | $0.042 / 1M input | **~$0.35 – $0.65** | Default OpenRouter backend |
| **Self-hosted `d1` on Modal T4s** | $0.59 / T4-hr (40 shards) | **~$5 – $25** | $0 API; local GPU is ~$0 |
| **GPT-5 batch-rank (813 batches)** | $1.25 / $10 per 1M in/out | **~$20 – $80** | Reasoning tokens dominate |
| **GPT-5 per-sample (AlpaGasus-style)** | $1.25 / $10 per 1M in/out | **~$60 – $120** | Output + reasoning per sample |

---

### Caveats & Limitations

- **Single training seed per split**: the ± in the $k=4$ table captures `gpt-4o` judge variance only, not SFT seed variance.
- **No size-matched random-subset SFT baseline yet**: the curation pipeline emits `random_control.json`, but only Full Alpaca and AlpaGasus-9k were fine-tuned for comparison so far.
- **Older base model & dataset**: Llama-2-7B + Alpaca-52k mirrors the original AlpaGasus setup rather than a 2026 post-training mix (e.g. Tulu 3 / Nemotron SFT on a current base model with capability evals like IFEval / MMLU-Pro).
- **Manifest metadata quirk**: `reports/alpaca52k-d1-stackrank-MANIFEST.json` records `"backend": "mock"` because the Modal `reduce` step instantiates `MultiKeepCurator` with a mock client purely to materialize sets from already-scored shards; all 52,002 rows in `shards/shard_*.jsonl` were scored by real Ollama `d1`.

---

## Reproducing

Run the stages in order. Each `modal run --detach` returns as soon as the job is queued. Wait until that Modal app finishes before starting the next stage (`modal app list`, or the dashboard). Curation writes the volume that training reads. Training writes the adapters that judging reads.

### Once

```bash
uv sync --extra modal
modal token new

# Training logs. The secret must contain WANDB_API_KEY.
modal secret create wandb-api-key WANDB_API_KEY="$WANDB_API_KEY"

# Pairwise judge. The secret must contain OPENAI_API_KEY.
modal secret create openai-api-key OPENAI_API_KEY="$OPENAI_API_KEY"
```

Offline check that the stack-rank code runs, with a mock scorer and no GPU:

```bash
uv sync
uv run alpagasus-jev --config configs/smoke.yaml smoke --limit 64
```

### Modal: the experiment that produced these results

`d1` is pulled inside the curation containers. Scoring uses Ollama `/v1/systemone` on T4s. Fine-tunes use A100-80GB. Judging uses the OpenAI API.

```bash
# 1. Score Alpaca-52k with d1 and write the keep-8/10/16/32 splits.
#    Volume: alpagasus-jev-data → /vol/alpagasus-jev/alpaca52k-d1-stackrank/
modal run --detach modal_apps/curate.py \
  --model d1 --batch-size 64 --keep-sizes 8,10,16,32 \
  --shard-batches 20 --max-containers 40

# 2. After curation finishes: train the 15% subset and AlpaGasus-9k, then judge them.
#    Models: sft-set2-keep10, sft-alpagasus-9k
#    Judge: Vicuna-80 + MT-Bench slices (N = 160), one pass at temperature 0
modal run --detach modal_apps/experiments.py

# 3. After step 2's training is done: train the 50% subset and full Alpaca.
#    Models: sft-set4-keep32, sft-alpaca-full-52k
#    This launch does not judge.
modal run --detach modal_apps/experiments.py --extra-sft-only

# 4. After step 3 finishes: one pairwise pass among 15%, 50%, and full Alpaca.
#    Same 160-prompt suites, temperature 0
modal run --detach modal_apps/experiments.py --extra-eval-only

# 5. After step 3 finishes: Koala-180 + WizardLM-218 (N = 398), one pass at temperature 0
modal run --detach modal_apps/experiments.py --paper-eval-only
```

Steps 4 and 5 both read the adapters from step 3. They can run at the same time. Step 4 does not have to finish before step 5.

Optional extra judge passes on the cached 160-prompt generations (temperature 0.7). These measure judge variance. They are not required to reproduce the single-pass tables.

```bash
modal run --detach modal_apps/experiments.py --rejudge-runs 2,3,4 --judge-temperature 0.7
```

### Local scoring only

This scores the full 52,002 rows on the machine running Ollama. It does not train or judge. Expect many hours on one GPU.

```bash
ollama pull d1
./scripts/run_alpaca52k_d1_curate.sh
```

Same command without the shell wrapper:

```bash
uv run alpagasus-jev --config configs/alpaca52k_d1.yaml curate-multi \
  --output-dir data/outputs/alpaca52k-d1-stackrank \
  --ollama-model d1 --batch-size 64 --keep-sizes 8,10,16,32
```

The client can also send the same `noul` question to a hosted decisions API (`backend: openrouter`, `OPENROUTER_API_KEY`) or a mock scorer (`backend: mock`). Those paths were not used for the reported `d1` scores.

---

## Project Layout

```text
configs/               experiment YAML presets
prompts/               JEV `noul` accuracy rubric
data/eval_suites/      pinned Vicuna-80, MT-Bench slices, Koala-180, WizardLM-218
data/fixtures/         small Alpaca-format sample for offline smoke
src/alpagasus_jev/     d1/Ollama client, stack-rank curator, SFT recipe/runner, pairwise judge
modal_apps/            Modal parallel curation (`curate.py`) + SFT/eval orchestration (`experiments.py`)
scripts/               shell runners, local paper-suite judge, one-page PDF/PNG builders
reports/               judge summaries, k=4 aggregate, paper-suite overview, and PDF/PNG one-pagers
```
