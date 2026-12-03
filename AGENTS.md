# Instructions for AI agents working in this repository

These rules apply to any coding or writing agent (Claude Code, Codex, Kimi and others) that
changes this repository or uses its results.

## Editing the paper or quoting results

When you edit the Mem++ paper, a rebuttal, a revision, slides or any write-up that quotes
Mem++ numbers, use the current results and follow the rules below. The source of truth is
[`docs/evaluations/2026-12-02-turn-context/`](docs/evaluations/2026-12-02-turn-context/README.md)
(`README.md` for the protocol and tables, `results.json` and the `*_summary.json` files for the
exact values). Older sections of the top-level README are the record of what the original
paper reported, not the current state.

### Numbers to use

- **LongMemEval<sub>S</sub>: report all 500 questions.** The 470-question non-abstention set is
  retired. Do not report 470 as the main number and do not mix 470 and 500 numbers in one
  table. Current values (3-run mean, `gpt-4.1-mini` answerer): default recall 74.80, turn-context
  recall with the Opus 5.5 selector 80.20, Δ +5.40 (95% CI 2.53 to 8.27). The 30 abstention
  questions alone are too few to separate the arms; say so if you break them out.
- **LoCoMo: report all 1,540 questions** (category 5 excluded), 3-run means: default 86.69,
  turn-context 88.55, Δ +1.86 (95% CI 0.52 to 3.25). The default baseline (86.7 to 87.0) is
  higher than the paper's 81.5. The likely cause is that the paper's runs shared one project
  across conversations and the current harness gives each conversation its own scope; this is
  unmeasured, so call it likely, not proven.
- **OrgMemBench (medium, 73 questions):** `gpt-4.1-mini` answerer, default 53.66, turn-context
  60.74, Δ +7.07 (95% CI 1.22 to 13.44); `gpt-4o-mini` answerer +1.91 (−4.60 to 8.47), not
  significant. These come from `eval/run_orgmembench.py`, a reconstruction of the paper
  protocol whose default scores differ from the paper's (48.4 vs 44.2 and 53.7 vs 57.6). Do not
  put them in the same table as the paper's original OrgMemBench numbers without saying so.
- **Budget-matched comparison:** at the same 8 records the selector beats default top-8 by
  +16.43 on LoCoMo; against top-24, +5.32. Prefer these over claims that depend on unequal
  context sizes.

### Claims you may and may not make

- Turn-context recall is **read-time selection** over a wider, non-destructive pool (Mem++
  recall plus vector and keyword lanes, one listwise LLM call). It keeps the paper's thesis:
  no LLM calls at write time. Say plainly that it adds one LLM call per read.
- **The gain depends on a strong selector.** With `gpt-4.1-mini` as selector LoCoMo regresses
  (−1.69, CI −3.20 to −0.17); Haiku 4.5 is no better than default on LoCoMo (−0.48) or
  LongMemEval<sub>S</sub> (−0.87). Never present turn-context recall as a free or model-agnostic
  gain.
- Always state cost and latency next to a gain: about $0.035 per question on LoCoMo and about
  $0.16 on LongMemEval<sub>S</sub> and OrgMemBench, with 4 to 10 s added at the median.
- **No RAG comparison was run** with turn-context recall. Do not claim it beats RAG; the paper's
  RAG numbers come from a different harness and runs. A matched RAG baseline (same encoder,
  budget and date bound) is still open work.
- The *k* sweep (k = 100 and 200 better than 50) ran on a 308-question LoCoMo subset with one
  run per arm. Call it preliminary; it was not confirmed on the full set.
- Report every delta with its n and 95% CI. If the CI includes zero, write "not significant",
  not "improves".
- The selector prompt in this repository is domain-neutral and differs from any internal
  version; cite the `pipeline_version` recorded in the results when you name a configuration.

## Code changes

- Keep `default` recall behaviour and its published numbers unchanged; turn-context recall stays
  opt-in (`MEMORY_TURN_CONTEXT=1` or `--recall turn_context`).
- Run `uv run --frozen pytest -q tests tests_engine eval/tests -p no:cacheprovider` before
  committing.
- This repository is public. Never commit secrets, customer or personal data, internal
  hostnames, local paths or local database names; results go in `docs/evaluations/<date>-<name>/`
  as summaries, not raw run logs (`runs/` is gitignored).
