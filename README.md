# Ground Truth Agent — Evals & Data Quality for Human Demonstration Data

A ground-truth pipeline for a **synthetic** egocentric demonstration
dataset: episodes are sampled for human review, annotated by simulated
annotators, scored for inter-annotator agreement, adjudicated into gold
labels, checked by five data-quality detectors, and summarised — with
uncertainty intervals — in a **draft quality report behind a human
gate**. Nothing publishes without approval, and publishing happens
exactly once.

Built for the Mecka AI Member of Technical Staff, Evals & Data Quality
application. Not affiliated with Mecka. **All data is synthetic** — see
the honesty section.

## Live demo

https://mandy8639.github.io/ground-truth-agent/ — the dashboard served
from GitHub Pages, running entirely in the browser from a frozen
snapshot of the real API data. Approve/publish need the live API: run
the FastAPI backend locally (see "Run it").

## Why this maps to evals & data quality work

Ground truth is the product: every downstream eval is only as good as
the labels it is scored against. This project runs the full loop an
evals/data-quality engineer owns:

- **Ground-truth pipeline** — a seeded generator creates the dataset
  *and records which episodes are defective*, so quality claims are
  measured against known truth, not asserted.
- **Sampling strategy** — the review queue combines stratified sampling
  (every task × capture-site stratum represented) with
  uncertainty-directed sampling (low tracking confidence, low
  auto-labeler confidence first), with a stated rationale per episode.
- **Agreement measurement** — three simulated annotators with different
  reliability profiles (0.92 / 0.85 / 0.75) rate the sample; percent
  agreement and pairwise Cohen's kappa are computed for real.
- **Adjudication** — disagreements resolve by majority vote, label ties
  by the highest-reliability annotator, and every disagreement is logged.
- **Uncertainty reporting** — Wilson score intervals for defect rates
  per detector and per task, plus a bootstrap CI on agreement.
- **Eval protocol** — detectors are scored (precision/recall) against
  the generator's known defect truth on the sampled set, per-task/site
  quality verdicts are issued, and the report ships only through the
  human gate. A frozen eval (34 cases) pins the whole pipeline down.

**Measured results (synthetic data, $0.00, computed by the code):**

| Check | Result |
| --- | --- |
| Tests | 27/27 pass, ruff check clean |
| Frozen eval | 34/34 pass — kappa_fixture 8/8, sampling_determinism 6/6, sampling_coverage 2/2, detector 10/10, gate 8/8 |
| Frozen hash | `695c4d5e276ed9cc3bf9c4b52dc20566c39dda3265892d0b126010bc35208f1a` |
| Dataset | 240 synthetic episodes, 6 tasks, 4 capture sites, 12 demonstrators |
| Review sample | 60 episodes (30 uncertainty-directed + stratified fill) |
| Agreement (60 sampled, 3 annotators) | overall (all-three) agreement 0.7667; mean pairwise agreement 0.8389; mean pairwise Cohen's kappa 0.8044 |
| Pairwise kappas | ANN-A/ANN-B 0.8787 (agreement 0.90), ANN-A/ANN-C 0.7568 (0.80), ANN-B/ANN-C 0.7778 (0.8167) |
| Agreement bootstrap 95% CI | [0.6667, 0.8667] (1,000 resamples) |
| Adjudication | 60 gold labels, 14 disagreements logged and resolved |
| Detectors vs known truth (sampled set) | overall precision 0.9492, recall 0.9825 (TP 56 / FP 3 / FN 1) |
| Per-detector P/R | mislabel 1.0/0.9231 · tracking_dropout 1.0/1.0 · truncated 0.9167/1.0 · near_duplicate 1.0/1.0 · duration_anomaly 0.75/1.0 |

The honest misses are kept visible: the label-noise detector misses one
mislabel the adjudicated gold got wrong, the truncation detector fires
once on an episode whose segments the annotators over-flagged into gold
defect territory, and the duration-anomaly detector's 0.75 precision
reflects borderline durations inside the 0.5×–1.8× median band edge.
Nothing here is tuned to hide them.

## The pipeline

1. **Generator** (`generator.py`) — 240 episodes across household /
   commercial tasks (make coffee, fold laundry, assemble product, stock
   shelf, wipe surface, sort items), each with a pre-label from a
   simulated auto-labeler, hand/pose tracking confidence, duration,
   segment counts, demonstrator and capture-site ids. Defects are
   injected at known rates (mislabel ~12%, tracking dropout ~10%,
   truncated ~10%, near-duplicate ~8%, duration anomaly ~8%) and the
   truth is recorded per episode.
2. **Sampling** (`sampling.py`) — uncertainty score =
   0.5·(1 − tracking confidence) + 0.5·(1 − auto-label confidence);
   top-uncertainty half first, then round-robin across task × site
   strata.
3. **Annotation** (`annotation.py`) — simulated annotators, seeded per
   (episode, annotator) so runs reproduce exactly.
4. **Agreement** (`agreement.py`) — percent agreement, Cohen's kappa
   from the marginals, Wilson intervals, bootstrap CI.
5. **Adjudication** (`adjudication.py`) — majority + reliability
   tie-break → gold labels, with a disagreement log.
6. **Detectors** (`detectors.py`) — label noise (auto-label vs gold),
   tracking dropout (confidence < 0.60 or min < 0.30), truncation
   (segments < expected), near-duplicate (same task/demonstrator/
   segments, duration within 1%), duration anomaly (outside
   0.5×–1.8× of the task median). Each flag carries a reason.
7. **Report + gate** (`report.py`) — the draft report (verdicts per
   task/site, detector P/R, agreement with CIs) sits behind a human
   gate: publish without approval is refused, publish after approval
   happens exactly once, a second publish is refused (at-most-once,
   resume-after-approval).

## The three MCP tools

Exactly three, all read-only or draft-only. Nothing else may touch the
pipeline.

| Tool | What it does |
| --- | --- |
| `build_review_sample` | Builds the stratified + uncertainty-directed review queue, each episode with its rationale. |
| `run_quality_detectors` | Runs the five detectors, scores them against the known defect truth on the sampled set, and returns Wilson intervals. Changes nothing. |
| `draft_quality_report` | Drafts the dataset quality report (verdicts, agreement, detector scores, uncertainty). Draft only, never publishes. |

Served by a Python MCP server (`python -m ground_truth.mcp_server`,
FastMCP over stdio) wrapping the same functions the API uses.

## Run it

```bash
python3 -m venv .venv && .venv/bin/pip install -e .
.venv/bin/python -m pytest tests/ -q            # 27 tests
.venv/bin/python eval/run_eval.py               # frozen 34-case eval
.venv/bin/uvicorn ground_truth.api:app --reload # http://localhost:8000
cd frontend && npm install && npm run build     # dashboard (served at /)
.venv/bin/python -m ground_truth.mcp_server     # MCP server (stdio)
```

## Honesty section

- Built for a Mecka AI MTS, Evals & Data Quality application. Not
  affiliated with Mecka. **All data is synthetic.**
- Every episode, demonstrator, capture site, annotator, and rating is
  generated by seeded code in this repo; the words "SYNTHETIC DATA"
  appear in the dashboard banner, the data snapshot, and this README.
  No real human demonstration data, robot data, or production dataset
  is used or claimed.
- The annotators are simulated reliability profiles, not people;
  agreement numbers measure the pipeline's math against those profiles,
  not agreement among real annotators.
- Detector precision/recall are measured against the generator's own
  recorded defect truth on this synthetic dataset — they prove the
  pipeline measures what it claims to measure, not that these
  thresholds are right for a real demonstration corpus.
- The frozen eval is synthetic and proves the pipeline applies its own
  sampling, agreement, detector, and gate rules correctly on frozen
  cases — it is not production proof.
- The dashboard snapshot is verbatim API output captured by
  `scripts/capture_snapshot.py`; no number in it is invented.
