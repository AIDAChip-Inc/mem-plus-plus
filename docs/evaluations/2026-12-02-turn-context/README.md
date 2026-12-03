# Turn-context recall — 2026-12-02

Self-run evaluation of the opt-in **turn-context** read path against Mem++'s default
recall on LoCoMo, OrgMemBench and LongMemEval<sub>S</sub>. Engine base `c224b61` plus
the change that adds `memory/turn_context/`. These are self-run results, not a
reproduction of the paper's tables and not a leaderboard submission.

**Bottom line**

- With a strong selector (`claude-opus-5-5`, effort medium) turn-context recall beats
  default recall on all three benchmarks with the `gpt-4.1-mini` answerer: LoCoMo +1.86
  points (n = 1,540, 95% CI 0.52 to 3.25), OrgMemBench +7.07 (n = 73, CI 1.22 to 13.44),
  LongMemEval<sub>S</sub> +5.96 (n = 470, CI 2.98 to 8.94; +5.40 on all 500, CI 2.53 to
  8.27). With the `gpt-4o-mini` answerer on OrgMemBench the gain, +1.91 (CI −4.60 to
  8.47), is not significant. The answerer reads 7 to 14 records on average instead of 50.
- The selector model matters. With `gpt-4.1-mini` as selector, LoCoMo **regresses** by
  1.69 points (CI −3.20 to −0.17). With `claude-haiku-4-5` it is level with default on
  LoCoMo (−0.48, CI −1.90 to 0.91) and LongMemEval<sub>S</sub> (−1.56, CI −5.60 to 2.41).
- The Opus selector costs $0.035 per question on LoCoMo, $0.159 on LongMemEval<sub>S</sub>
  and $0.361 on OrgMemBench, and adds about 3.7 to 9.7 s median latency per recall.

Per-question raw results are not committed (`runs/` is gitignored); the summary JSONs
every number below comes from are in this folder.

## What turn-context recall adds

`recall_facts` returns the top *k* rows of one hybrid ranking. Turn-context recall
(`memory/turn_context/`, off by default) instead builds a wider pool and lets one LLM call
choose from it, at read time:

1. **Lanes, in parallel.** `recall` (the default hybrid recall at *k*, unchanged), `vector`
   (pgvector cosine on the request, top 24) and `keyword` (OR of the 14 most salient request
   terms on the full-text index, top 24, idf from the same scope and as-of bound). The
   lanes see exactly the rows `recall_facts` may see: same scope, same `occurred_at` bound.
2. **Fuse** into one de-duplicated pool (LoCoMo: 58.2 rows on average at *k* = 50).
3. **One listwise gate.** The pool is shuffled with a per-turn seed and rendered for the
   selector with the "F2" excerpt render (rows of up to 2,000 characters whole; longer rows
   as head 600 + up to 1,000 characters of the most salient middle sentences + tail 400; no
   model call). The selector returns the rows it keeps (labelled `needed` or `related`) and
   a `maybe` list. **Kept and maybe rows are both delivered**, kept first.
4. **Bounded fallback.** If the gate fails or passes its time cap (30 s), the first
   `MEMORY_TURN_CONTEXT_NO_LLM_MAX_ROWS` pool rows are delivered instead. Over all
   benchmark runs below this happened once (one Opus timeout in 1,540 LoCoMo questions).

The pipeline also has a **conversation window** (prior chat messages shape the lane
queries) and a **live-context dedup** (drops same-session memories the agent still holds
in its context). Both are for agent use and are **inactive on these benchmarks**: a
benchmark question carries no prior chat, so the window is the request alone, and there
is no live session, so the dedup is a no-op (`NoLiveContext`).

Each run records a `pipeline_version` hash of everything the gate's judgement depends on
(prompt, render, lanes, model, effort).

## Protocol

- **Models as in the paper.** Answerers `gpt-4.1-mini` (all benchmarks) and `gpt-4o-mini`
  (OrgMemBench); judge `gpt-4o-mini` at temperature 0. Judge prompts: `mem0` for LoCoMo,
  the official `longmemeval` prompts for LongMemEval<sub>S</sub>, the benchmark's own rubric
  judge for OrgMemBench. Answer prompt `memory-research-answer-v2` (LoCoMo, LongMemEval),
  the benchmark's neutral answerer for OrgMemBench.
- **Paper settings** (the README's per-benchmark table), *k* = 50 unless stated: LoCoMo
  with `text-embedding-3-small`, weights 1/1/2, 200 candidates, disjunctive matching;
  LongMemEval<sub>S</sub> with `text-embedding-3-small`, 1/1/4, 50 candidates, conjunctive;
  OrgMemBench with ONNX MiniLM-384, 1/1/4, 50 candidates, conjunctive.
- **Per-example scopes.** Every LoCoMo conversation, LongMemEval question and OrgMemBench
  run has its own project scope (`per-benchmark-example-project-v1`).
- **No tuning on benchmark data.** The selector prompt, render and lane settings were not
  changed on these benchmarks' results. The *k* sweep below is reported, not adopted: the
  default stays *k* = 50.
- **Repeat runs.** Where an arm says "3-run mean", run 1 is the harness run and runs 2–3
  re-answer and re-judge the **identical** handed-over records (no new retrieval, no new
  selector call; 0 prompt-token mismatches). The spread therefore measures answer and judge
  noise, not selector noise. OrgMemBench runs the judge with seeds 1, 2, 3.
- **Statistics.** Paired deltas over questions, 95% percentile bootstrap CI with 10,000
  resamples (seed 0; OrgMemBench seed 20261202). "Gold-evidence recall" is
  `eval.metrics.recall_at_k` of the gold evidence turns over the records actually handed to
  the answerer.
- **Selector cost** is metered from the provider's returned token usage at list price
  (`memory/llm.py`); a call with no usage is counted as unmetered (1 call in all runs).
  Answer and judge cost are harness estimates.

Commands (keys in the environment; `--reuse-ingest` reuses an already-ingested scope):

```bash
# LoCoMo, default vs turn-context (selector model via env)
export MEMORY_EMBEDDING_BACKEND=openai
uv run --extra openai --extra llm python -m eval.run_locomo --k 50 \
    --answer-model gpt-4.1-mini --judge-model gpt-4o-mini --judge-prompt mem0 \
    --workers 3 --reuse-ingest --recall default --out runs/locomo_default.json
MEMORY_TURN_CONTEXT_GATE_MODEL=claude-opus-5-5 MEMORY_TURN_CONTEXT_GATE_EFFORT=medium \
uv run --extra openai --extra llm python -m eval.run_locomo --k 50 \
    --answer-model gpt-4.1-mini --judge-model gpt-4o-mini --judge-prompt mem0 \
    --workers 3 --reuse-ingest --recall turn_context --out runs/locomo_tc_opus.json
# 308-question subset: add --fraction 0.2; recall-lane-only ablation: MEMORY_TURN_CONTEXT_LANES=recall

# LongMemEval_S (470 by default; --no-exclude-abstention for all 500)
MEMORY_EMBEDDING_BACKEND=openai MEMORY_RRF_W_VECTOR=4 MEMORY_CANDIDATE_LIMIT=50 MEMORY_LEXICAL_OR=0 \
uv run --extra openai --extra llm python -m eval.run_longmemeval --k 50 \
    --answer-model gpt-4.1-mini --judge-model gpt-4o-mini --workers 4 \
    --no-exclude-abstention --recall turn_context --out runs/lme_tc.json

# OrgMemBench (phases share --out; the runner sets the Table 6 profile itself)
O="--orgmembench-dir ../orgmembench --out runs/orgmem"; RUN=$(uuidgen)
uv run --extra openai --extra llm python -m eval.run_orgmembench ingest $O --run-id $RUN
for r in default turn_context; do
  uv run --extra openai --extra llm python -m eval.run_orgmembench retrieve $O --run-id $RUN --recall $r
  for a in gpt-4o-mini gpt-4.1-mini; do
    uv run --extra openai --extra llm python -m eval.run_orgmembench answer $O --recall $r --answerer $a
    uv run --extra openai --extra llm python -m eval.run_orgmembench judge  $O --recall $r --answerer $a   # seeds 1,2,3
  done; done
uv run --extra openai --extra llm python -m eval.run_orgmembench summarize $O
```

The paid runs went through a local wrapper that only meters selector spend and stops the
run past a cap; it changes nothing the harness does. The re-answer runs used a local
script that replays the stored records through the same answer and judge functions.
Neither is committed.

## LoCoMo — full 1,540 questions

Source: [`locomo_summary.json`](locomo_summary.json),
[`haiku_full_summary.json`](haiku_full_summary.json). Category 5 excluded, *k* = 50,
`gpt-4.1-mini` answerer, 3-run mean ± sd across runs.

| Arm | Accuracy | Records handed | Context tokens | Gold-evidence recall | Selector $/q | Recall p50 / p95 (s) |
|---|---|---|---|---|---|---|
| Default recall | 86.69 ± 0.28 | 50 | 2,976 | 0.880 | – | 0.44 / 0.57 |
| Selector `claude-opus-5-5` (medium) | **88.55 ± 0.04** | 8.03 | 527 | 0.885 | 0.0349 | 4.14 / 8.37 |
| Selector `claude-haiku-4-5` (no effort) | 86.21 ± 0.10 | 4.80 | 333 | 0.820 | 0.0060 | 2.62 / 5.24 |
| Selector `gpt-4.1-mini` | 85.00 ± 0.22 | 3.76 | 253 | 0.788 | 0.0020 | 2.75 / 6.02 |

Paired deltas on per-question 3-run means (n = 1,540):

| Pair | Δ points | 95% CI | Questions better / worse |
|---|---|---|---|
| Opus − default | +1.86 | 0.52 to 3.25 | 99 / 61 |
| Haiku − default | −0.48 | −1.90 to 0.91 | 85 / 93 |
| gpt-4.1-mini − default | **−1.69 (regression)** | −3.20 to −0.17 | 86 / 114 |
| Opus − Haiku | +2.34 | 1.06 to 3.64 | 94 / 53 |
| Opus − gpt-4.1-mini | +3.55 | 2.14 to 5.00 | 115 / 55 |

By category, Opus − default: temporal +4.15 (CI 0.42 to 8.10, n = 321), multi-hop +2.48
(−0.95 to 5.91, n = 282), open domain +2.43 (−5.56 to 10.42, n = 96), single-hop +0.71
(−0.63 to 2.02, n = 841). The `gpt-4.1-mini` selector regresses multi-hop (−3.90, CI
−7.33 to −0.59) and single-hop (−1.86, CI −3.53 to −0.20). Haiku gains on temporal
(+4.47, CI 0.62 to 8.41) and loses, not significantly, on open domain (−6.25, CI −14.24 to
1.39).

### Same-size baselines and lane ablation

Source: [`locomo_paper_summary.json`](locomo_paper_summary.json). Single runs. Does the
gain come from selection, or just from handing over fewer rows? Default recall at the
selector's size does far worse:

| Arm | n | Accuracy | Records | Gold-evidence recall |
|---|---|---|---|---|
| Default *k* = 8 | 1,540 | 72.14 | 8 | 0.613 |
| Default *k* = 24 | 1,540 | 83.25 | 24 | 0.798 |
| Default *k* = 50 | 1,540 | 87.01 | 50 | 0.880 |
| Opus selector, *k* = 50 | 1,540 | 88.57 | 8.03 | 0.885 |

Opus selector − default *k* = 8: +16.43 (CI 14.35 to 18.57); − default *k* = 24: +5.32
(CI 3.70 to 7.01); − default *k* = 50 (run 1 only): +1.56 (CI 0.13 to 3.05).

**Lane ablation** (recall lane only vs all three lanes, same Opus selector, on a
deterministic 85% sample of 1,309 questions for budget): 86.94 vs 88.77, three lanes
+1.83 (CI 0.61 to 3.06, 45 better / 21 worse). With the recall lane alone the pool is the
50 recall rows; the vector and keyword lanes add 8.2 rows on average.

### Pool size *k* (308-question subset)

Source: [`ksweep_summary.json`](ksweep_summary.json). `--fraction 0.2` (308 questions),
single runs, Opus selector. *k* is the recall lane's depth (default arms: rows handed over).

| Arm | Accuracy | Δ vs default *k* = 50 (95% CI) | Records handed | Gold-evidence recall | Selector $/q |
|---|---|---|---|---|---|
| Default *k* = 50 | 86.36 | – | 50 | 0.902 | – |
| Default *k* = 100 | 88.96 | +2.60 (0.32 to 5.19) | 100 | 0.935 | – |
| Default *k* = 200 | 88.64 | +2.27 (−0.65 to 5.52) | 200 | 0.982 | – |
| Selector *k* = 25 | 88.31 | +1.95 (−0.97 to 4.87) | 7.64 | 0.878 | 0.0286 |
| Selector *k* = 50 | 88.96 | +2.60 (−0.32 to 5.52) | 7.95 | 0.905 | 0.0345 |
| Selector *k* = 100 | 91.56 | +5.19 (1.95 to 8.77) | 8.36 | 0.925 | 0.0516 |
| Selector *k* = 200 | 91.88 | +5.52 (1.95 to 9.09) | 8.44 | 0.964 | 0.0855 |

A deeper pool helps the selector (*k* = 200 vs selector *k* = 50: +2.92, CI 0.00 to 5.84)
at a higher selector cost. The default was not changed on this result.

### Selector ladder (308-question subset)

Source: [`ladder_summary.json`](ladder_summary.json). Same 308 questions, *k* = 50, single
runs; the full-run Haiku result above supersedes its subset row.

| Selector | Accuracy | Δ vs default (95% CI) | Records | Gold-evidence recall | Selector $/q | Gate p50 / p95 (s) |
|---|---|---|---|---|---|---|
| none (default) | 86.36 | – | 50 | 0.902 | – | – |
| `gpt-4.1-mini` (from the full run) | 84.42 | −1.95 (−5.52 to 1.62) | 3.61 | 0.787 | 0.0020 | 1.98 / 5.10 |
| `gpt-4.1` | 87.01 | +0.65 (−2.60 to 3.90) | 3.53 | 0.829 | 0.0097 | 1.05 / 1.94 |
| `claude-haiku-4-5` | 88.31 | +1.95 (−0.97 to 5.19) | 4.95 | 0.847 | 0.0060 | 1.99 / 4.60 |
| `claude-sonnet-4-6` (medium) | 88.31 | +1.95 (−1.62 to 5.52) | 4.99 | 0.865 | 0.0183 | 3.93 / 10.76 |
| `claude-opus-5-5` (medium) | 88.96 | +2.60 (−0.32 to 5.52) | 7.95 | 0.905 | 0.0345 | 3.73 / 7.53 |

On 308 questions no selector separates from default. On the full 1,540 the Haiku subset
gain (+1.95) did not hold (−0.48).

## OrgMemBench — medium tier, 73 questions

Source: [`orgmem_summary.json`](orgmem_summary.json). Harness `eval/run_orgmembench.py`, a
rebuild of the paper protocol that imports the benchmark's own corpus loader, neutral
answerer (with its 40,000-character context clamp) and rubric judge from an OrgMemBench
checkout (commit `5841da38`) and calls them unchanged. Judge `gpt-4o-mini`, temperature 0,
seeds 1–3; score = mean ± sd across the three judge seeds. Selector Opus 5.5 (medium); its
selections are shared by both answerers.

| Answerer | Paper Mem++ | Default (this harness) | Turn-context | Δ (95% CI) |
|---|---|---|---|---|
| `gpt-4.1-mini` | 57.6 ± 0.1 | 53.66 ± 0.26 | **60.74 ± 0.59** | +7.07 (1.22 to 13.44) |
| `gpt-4o-mini` | 44.2 ± 0.1 | 48.42 ± 0.54 | 50.33 ± 0.40 | +1.91 (−4.60 to 8.47) |

The rebuilt harness does not reproduce the paper's default numbers (−3.9 and +4.2 points),
so compare the two arms with each other, not with the paper.

By category (n: C1 15, C2 15, C3 7, C4 15, C5 15, C6 6), turn-context − default:

| Answerer | C1 Supersession | C2 Provenance | C3 Bi-temporal | C4 Audit replay | C5 Justification | C6 Contradiction |
|---|---|---|---|---|---|---|
| `gpt-4.1-mini` | +11.39 | +9.35 (CI 3.89 to 15.83) | +8.73 | +2.96 | −0.01 | +16.67 |
| `gpt-4o-mini` | +7.78 | −3.33 | −4.76 | −5.81 | +2.22 | +26.67 |

Only C2 with `gpt-4.1-mini` has a CI that excludes zero; the `gpt-4o-mini` losses on C2,
C3 and C4 are not significant but are losses.

**The 40,000-character clamp.** Default recall hands over 49.8 rows (105,240 characters on
average), so the clamp cuts the context on all 73 questions and only 19.2 rows reach the
answerer. The selector hands over 13.9 rows (31,869 characters); the clamp cuts 20 of 73
questions and 11.3 rows reach the answerer.

**Gold evidence reaching the answerer** (after the clamp): default 0.587, turn-context
0.789. Over all retrieved rows: default 0.749, turn-context 0.805; over the selector's whole
pool (62.5 rows): 0.825.

## LongMemEval<sub>S</sub>

Source: [`lme_summary.json`](lme_summary.json), [`lme_notes.json`](lme_notes.json).
*k* = 50, `gpt-4.1-mini` answerer, official `longmemeval` judge prompt, one scope per
question, 3-run mean ± sd.

**Coverage.** All three arms ran the identical 500 questions (470 non-abstention + 30
abstention); deltas are paired on the same questions. Before the runs, 4 scopes left partly
ingested by an interrupted earlier run were deleted and, with 126 empty scopes,
re-ingested; all 500 scopes were then checked to hold their expected turn count. The Opus
arm ran in three parts and the Haiku arm in two, with identical code and settings, and the
parts were merged.

| Arm | n | Accuracy | Records | Context tokens | Gold-evidence recall | Selector $/q | Recall p50 / p95 (s) |
|---|---|---|---|---|---|---|---|
| Default (470) | 470 | 74.68 ± 0.21 | 50 | 10,342 | 0.972 | – | 0.51 / 3.27 |
| Opus 5.5 (medium) (470) | 470 | **80.64 ± 0.77** | 6.82 | 1,344 | 0.942 | 0.158 | 4.56 / 9.20 |
| Haiku 4.5 (no effort) (470) | 470 | 73.12 ± 0.25 | 3.98 | 763 | 0.778 | 0.028 | 2.64 / 5.23 |
| Default (500) | 500 | 74.80 ± 0.20 | 50 | 10,355 | 0.961 | – | 0.51 / 3.06 |
| Opus 5.5 (medium) (500) | 500 | **80.20 ± 0.69** | 6.77 | 1,326 | 0.901 | 0.159 | 4.58 / 9.22 |
| Haiku 4.5 (no effort) (500) | 500 | 73.93 ± 0.42 | 3.84 | 738 | 0.735 | 0.028 | 2.60 / 5.20 |

| Pair | n | Δ points | 95% CI | Questions better / worse |
|---|---|---|---|---|
| Opus − default (470) | 470 | +5.96 | 2.98 to 8.94 | 54 / 21 |
| Haiku − default (470) | 470 | −1.56 | −5.60 to 2.41 | 51 / 60 |
| Opus − Haiku (470) | 470 | +7.52 | 3.90 to 11.21 | 70 / 31 |
| Opus − default (500) | 500 | +5.40 | 2.53 to 8.27 | 55 / 23 |
| Haiku − default (500) | 500 | −0.87 | −4.60 to 2.87 | 55 / 60 |
| Opus − Haiku (500) | 500 | +6.27 | 2.73 to 9.73 | 70 / 37 |

By question type on 470, Opus − default: multi-session +14.05 (n = 121), temporal +7.09
(n = 127), preference +4.44 (n = 30), knowledge update +0.93 (n = 72), assistant 0
(n = 56), user 0 (n = 64). Haiku − default: multi-session +6.06, but preference −11.11,
single-session user −8.85, knowledge update −5.56. The Haiku selector handed over **zero
records on 44 of 500 questions**; Opus never did. The default arm's 74.68 matches the
paper's Mem++ 74.7 for this answerer. On the 30 abstention questions alone (3-run means)
Opus scores 73.3, default 76.7 and Haiku 86.7 (n = 30, too few to separate).

## Cost and latency

| Run | Selector | Questions | Selector $ (metered) | $/question | Gate p50 / p95 (s) |
|---|---|---|---|---|---|
| LoCoMo full | Opus 5.5 | 1,540 | 53.73 | 0.0349 | 3.69 / 7.93 |
| LoCoMo full | Haiku 4.5 | 1,540 | 9.29 | 0.0060 | 2.04 / 4.47 |
| LoCoMo full | gpt-4.1-mini | 1,540 | 3.12 | 0.0020 | 2.11 / 5.33 |
| LoCoMo recall-lane ablation | Opus 5.5 | 1,309 | 41.37 | 0.0316 | 3.52 / 7.49 |
| LoCoMo *k* sweep (25 / 100 / 200) | Opus 5.5 | 3 × 308 | 8.82 / 15.90 / 26.32 | 0.029 / 0.052 / 0.085 | – |
| OrgMemBench | Opus 5.5 | 73 | 26.32 | 0.361 | 9.71 / 24.10 |
| LongMemEval<sub>S</sub> | Opus 5.5 | 500 | 79.25 | 0.159 | 3.81 / 8.51 |
| LongMemEval<sub>S</sub> | Haiku 4.5 | 500 | 13.75 | 0.028 | 1.92 / 4.28 |

Selector cost scales with the pool's text: OrgMemBench rows are whole documents (83,500
selector input tokens per question), LongMemEval<sub>S</sub> rows are long chat turns,
LoCoMo rows are short (6,534 input tokens per question). Answer-side cost falls because the
answerer reads fewer tokens (LoCoMo: 628 vs 3,077 answer input tokens per question), but the
answerer models here are cheap, so the selector dominates total cost. Default recall
takes about 0.4–0.5 s at the median; the selector adds its own call on top. Answer and judge
spend per arm was under $3.

## Limitations

- **Selector strength matters; weak selectors hurt.** `gpt-4.1-mini` as selector is a
  significant LoCoMo regression (−1.69). Haiku 4.5 is level with default on LoCoMo and
  LongMemEval<sub>S</sub> and loses gold evidence (0.820 vs 0.880; 0.778 vs 0.972). Only the
  Opus 5.5 selector improved accuracy, and Haiku ran without an effort setting while Opus
  ran at medium effort.
- **Opus cost.** $0.035–$0.36 per recall, and 4–10 s median added latency (p95 up to 24 s on
  OrgMemBench). That is far above default recall's cost (no model call).
- **Single-run arms.** The same-size baselines, the lane ablation, the *k* sweep, the
  ladder and OrgMemBench's retrieval are single runs. Repeat runs elsewhere re-answer the
  same records, so no CI here includes selector run-to-run variance.
- **Partial coverage.** The LoCoMo lane ablation covers 1,309 of 1,540 questions.
- **OrgMemBench harness is a reconstruction.** `eval/run_orgmembench.py` reuses the
  benchmark's code but is not the paper's harness; its default scores differ from the paper's
  by −3.9 and +4.2 points. n = 73, with 6 and 7 questions in two categories.
- **LoCoMo default is higher than the paper.** Default recall scores 87.0 (run 1) against
  the paper's 81.5 for the same answerer and judge. The likely cause is the per-example
  project scopes this harness now uses; this was not measured.
- **Shared machine.** Latencies were measured with other runs sharing the machine and the
  database; the LongMemEval default arm also ingested 130 scopes while answering, which
  inflates its p95.
- **Agent-only stages untested here.** The conversation window and live-context dedup
  are inactive on all three benchmarks, so these results say nothing about them.
