# tsqlrel

**Perturbation-aware reliability of small open-weight Text-to-SQL models**

A reproducible research pipeline that asks: *when a user's question is perturbed (typos, synonyms, paraphrase,
word swaps, ...), do cheap, gold-free reliability signals still separate correct SQL from incorrect SQL, and does a
confidence model calibrated on clean questions stay calibrated?* The study separates a change in the **base rate**
(accuracy drops) from a change in **discrimination** (the signals rank right and wrong answers worse).

---

## Contents

1. [Project status](#1-project-status)
2. [Pipeline overview](#2-pipeline-overview)
3. [Installation](#3-installation)
4. [Quick start (synthetic run)](#4-quick-start-synthetic-run)
5. [Experiment plan and phases](#5-experiment-plan-and-phases)
6. [Running generation on Kaggle (session-limited GPU)](#6-running-generation-on-kaggle-session-limited-gpu)
7. [Analysis and outputs](#7-analysis-and-outputs)
8. [Design decisions that protect validity](#8-design-decisions-that-protect-validity)
9. [Troubleshooting](#9-troubleshooting)
10. [Known limitations](#10-known-limitations)
11. [Repository layout](#11-repository-layout)
12. [Reproducibility, licences and disclosure](#12-reproducibility-licences-and-disclosure)

---

## 1. Project status

| Component | State |
|---|---|
| Data, prompts, perturbations, executor, signals, metrics, calibration, analysis | Implemented; 24 automated tests pass |
| End-to-end pipeline | Verified only on **synthetic** data with a **fake** model |
| Hugging Face generation backend | **Unverified** on a real GPU (first real run is `tsqlrel selftest`) |
| Dr.Spider adapter | **Unverified**: the real file layout must be checked and converted by you |
| Test-suite evaluator wrapper (`testsuite.py`) | **Unverified**, optional |
| Real results | **None yet.** Every number from `tsqlrel synthetic` is labelled `SYNTHETIC` and is not a research result |

Novelty is **not** established by this repository. Run a dated literature search before making any "first" or
"novel" claim.

## 2. Pipeline overview

```
Spider dev ──► perturb (7 families) ──► prompts (gold-free) ──► LLM (greedy + N samples) ──► generations
                    │                                                                          │
                    └──► labels.jsonl (gold SQL lives ONLY here)                               │
                                                gold-free signals + execution-match label ◄────┘
                                                                  │
                  database-disjoint calibrators (clean_fit / mixed_loo / family_fit)
                                                                  │
   tables: per-family · paired delta vs clean · decomposition · transfer · ablation · baselines · efficiency
   plots : accuracy/AUROC · reliability · risk-coverage · delta-AUROC        + manifest.json (hashes, versions)
```

Perturbation families: `typo_char`, `typo_keyboard`, `casing_punct`, `filler`, `synonym`, `paraphrase_rule`, `word_swap`.
Signal groups: `exec`, `agree`, `shape`, `ground`, `logprob`, `qmeta`.

## 3. Installation

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,extra]"      # analysis machine (no GPU needed)
pip install -e ".[llm]"            # generation machine (GPU): torch, transformers, accelerate
python scripts/run_tests.py        # or: pytest -q      -> expect 24/24 passed
```

## 4. Quick start (synthetic run)

```bash
tsqlrel synthetic --out runs/synthetic
```

Builds toy databases, runs the fake model, computes all tables and figures (about 15 seconds). Output folders carry a
`SYNTHETIC` banner. Use it to learn the outputs, never to report results.

## 5. Experiment plan and phases

Do **not** start with the full experiment. Measure speed first, then scale.

| Phase | Settings | Purpose |
|---|---|---|
| A: smoke | `limit: 50`, `clean` set only, `n_samples: 3` | Confirm everything runs; measure seconds per question and VRAM. Smoke results are never reported |
| B: pilot (recommended start) | `limit: 200`, families `typo_char`, `synonym`, `word_swap`, `n_samples: 3` | First real, small results (about 800 questions) |
| C: full | `limit: null`, all families, `n_samples: 5` | Final study (1034 questions per set) |

Budget estimate: `hours = (number_of_sets × limit × seconds_per_question) / 3600`. Take `seconds_per_question` from
Phase A. If it is too slow, reduce `limit` or `n_samples` and record the change in your preregistration.

Preparation on your own machine (no GPU):

```bash
tsqlrel check-data --spider-dir data/spider                 # expect: 1034 questions, 20 databases, 0 missing
tsqlrel prepare    --config configs/spider_dev_qwen7b.yaml  # writes labels.jsonl and prompts/*.jsonl
tsqlrel audit      --config configs/spider_dev_qwen7b.yaml --families word_swap synonym --n 100
```

Fill the last column of each `audit_<family>.csv` by hand (is the meaning preserved?). A family below roughly 90%
meaning preservation should be reported as a *stress test*, not as meaning-preserving robustness.

## 6. Running generation on Kaggle (session-limited GPU)

Generation is **resumable**: every answer is appended to a JSONL file as soon as it is produced, and already-finished
question ids are skipped on restart. A 4-hour session limit therefore only means "run, back up, resume".

### 6.1 One-time preparation

1. In `configs/spider_dev_qwen7b.yaml` set `limit`, `families`, `n_samples` for your phase, and `load_in_4bit: true`.
2. Run `tsqlrel prepare ...` locally.
3. Create a Kaggle **Dataset** (e.g. `tsqlrel-data`) containing **only**:
   * the `tsqlrel/` project folder, and
   * `runs/<run_name>/prompts/` (gold-free).

   **Never upload `labels.jsonl`**, it contains the gold SQL.
4. Create a Kaggle Notebook and add the dataset as input. In *Session options* choose a **GPU T4** accelerator,
   **Internet = On** (needed to download the model; Kaggle may require phone verification), persistence = *Files only*.

### 6.2 Notebook cells

Cell 1: install and copy the project (adjust paths with `!ls /kaggle/input/tsqlrel-data`):

```python
!cp -r /kaggle/input/tsqlrel-data/tsqlrel /kaggle/working/tsqlrel
%cd /kaggle/working/tsqlrel
!pip install -q -e ".[llm]" bitsandbytes
!mkdir -p runs/spider_dev_qwen7b
!cp -r /kaggle/input/tsqlrel-data/spider_dev_qwen7b/prompts runs/spider_dev_qwen7b/
```

Cell 2: restore earlier progress (skip in the very first session). Add the previous notebook's **output** as an input:

```python
!mkdir -p runs/spider_dev_qwen7b/generations
!cp -r /kaggle/input/<previous-notebook-output>/gen_backup/* runs/spider_dev_qwen7b/generations/
```

Cell 3: self-test (first session only). The printed SQL must correctly answer the three questions. Copy the printed
`resolved revision` hash into `model.revision` in the config.

```python
!tsqlrel selftest --model Qwen/Qwen2.5-Coder-7B-Instruct
```

Cell 4: generate with a safety timeout so you keep time to back up:

```python
!timeout 3h30m tsqlrel generate --config configs/spider_dev_qwen7b.yaml
```

Cell 5: back up (run it every session, even if Cell 4 finished):

```python
!mkdir -p /kaggle/working/gen_backup
!cp -r runs/spider_dev_qwen7b/generations/* /kaggle/working/gen_backup/
!find /kaggle/working/gen_backup -name "*.jsonl" | xargs wc -l
```

### 6.3 Save, download, resume

1. Save a notebook version so `/kaggle/working/gen_backup` is stored as notebook output, **and** download it. Keep two copies.
2. Next session: attach the previous notebook output as input, run Cell 2, then Cell 4. The run continues where it stopped.
3. Generation is complete when, for every set, the line count in `gen_backup/<model_tag>/<set>.jsonl` equals the line
   count of `runs/<run_name>/prompts/<set>.jsonl`.

### 6.4 Quota discipline

Kaggle limits GPU hours per week; check your own quota in your profile. Stop the session when you are not generating.
Do Phases A and B first. Google Colab can serve as a fallback: the same commands apply.

### 6.5 After generation (no GPU needed)

Place the downloaded `generations/` folder in `runs/<run_name>/` and continue with [section 7](#7-analysis-and-outputs).

## 7. Analysis and outputs

```bash
tsqlrel build-table --config configs/spider_dev_qwen7b.yaml     # features + execution-match labels
tsqlrel analyze     --config configs/spider_dev_qwen7b.yaml     # tables, figures, manifest
tsqlrel latex --results runs/spider_dev_qwen7b/results_<model_tag> --out paper/tables
```

| Research question | Output | How to read it |
|---|---|---|
| RQ1a: how do perturbations change accuracy and signal quality? | `table_per_family.csv`, `table_delta_vs_clean.csv` | Paired deltas with database-cluster bootstrap intervals and Holm-adjusted p-values |
| RQ1b: does calibration break from base-rate shift or from lost discrimination? | `table_decomposition.csv` | Large ECE reduction after base-rate correction with unchanged AUROC suggests a prevalence shift |
| RQ2: which signal groups matter? | `table_ablation.csv`, `table_baselines.csv` | Drop in AUROC / rise in Brier when a group is removed |
| RQ3: does clean calibration transfer? | `table_transfer.csv` | `clean_fit` vs `mixed_loo` vs `family_fit` |
| Confident errors | `confident_error_share` in `table_per_family.csv` | Wrong answers on which all candidates agreed |
| Cost | `table_efficiency.csv` | Seconds, sequences, tokens and calls per question |

Every run writes `manifest.json` (package versions, git commit, config hash, file hashes). Every number in a paper
should trace to a table and a manifest.

## 8. Design decisions that protect validity

| Decision | Reason |
|---|---|
| Gold SQL only in `labels.jsonl`; prompts asserted gold-free; `compute_signals` has no gold argument | No leakage into generation or signals |
| Signals are gold-free (execution, error type, agreement, shape, grounding, log-probability) | Usable at inference time |
| Protocols use `GroupKFold` over `db_id` | Test databases are never seen when fitting (covered by a unit test) |
| Cluster bootstrap over databases; clean and perturbed resampled together | Rows within a database are not independent |
| Selective accuracy handles tied scores pro-rata | A constant score yields base accuracy at every coverage |
| Perturbations that leave a question unchanged are dropped | A family reports only on questions it modified |
| Unjudged examples (gold fails to execute) are counted and excluded explicitly | No silent label noise |
| `label_exec` is single-database execution match | Lenient oracle; the optional test-suite label must be verified before use |

## 9. Troubleshooting

| Symptom | Likely fix |
|---|---|
| `CUDA out of memory` | Set `load_in_4bit: true`; lower `max_new_tokens` |
| Model download fails | Kaggle Internet toggle off, or phone verification missing |
| `bitsandbytes` error | Reinstall in Cell 1 and confirm a T4 GPU is attached |
| JSON error when reading a generation file after a crash | Delete the (possibly truncated) last line of that file and rerun |
| Clean accuracy far below published 7B numbers | Check for empty `greedy_sql`, then inspect `extract_sql` and the prompt |
| `FileNotFoundError: dev.json` | `spider_dir` in the config is wrong |
| Cell stops after the session limit | Rerun Cell 4; finished questions are skipped |

## 10. Known limitations

* Execution match on one database over-accepts; two queries returning the same result do not prove correctness.
* Perturbations are rule-based, not human paraphrases; `word_swap` and `synonym` can change meaning (audit them).
* Spider and Dr.Spider may be contaminated in LLM pre-training or fine-tuning.
* Spider dev has 20 databases, so intervals are wide; pilot runs support no strong claims.
* The label-free EM base-rate correction assumes P(features | correct) is unchanged. Perturbations may violate this,
  and the synthetic run shows it can worsen calibration. Check the label-shift literature before presenting it as a contribution.
* Single benchmark family (Spider); no BIRD.

## 11. Repository layout

```
src/tsqlrel/   data · prompts · perturb · executor · generate · signals · metrics · calibrate
               pipeline · analysis · latex · testsuite (optional) · synthetic · cli
tests/         24 tests (metrics, perturbations, executor, gold barrier, database-disjoint folds, resume, end-to-end)
configs/       spider_dev_qwen7b.yaml · smoke_test.yaml
docs/          GUIDE.md (step-by-step, Roman Urdu) · MODELS.md (licence and version inventory)
notebooks/     kaggle_generate.py
scripts/       run_tests.py (pytest-free runner)
```

## 12. Reproducibility, licences and disclosure

* Pin the model revision hash (printed by `tsqlrel selftest` / `tsqlrel generate`) in the config, and record seeds.
* Record the licence and usage conditions of every model, dataset and library in `docs/MODELS.md`.
  "Open-weight" is not the same as "open-source".
* Code licence: MIT (`LICENSE`). Datasets and models keep their own licences.
* If AI tools assisted development, disclose this as your target venue and institution require.
