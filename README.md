# Quantitative Data Researcher assessment

This repository contains the three parts of the assessment: statistical and ML answers, a code review and corrected backtest, and a market-data case study of the Nifty 50 and Nifty Bank indices.

- `part_a/answers.pdf` - answers to all six Part A questions.
- `part_b/part_b_review.pdf` - identified issues, fixes and the expected Sharpe discussion.
- `part_b/backtest.py` - corrected, chronological walk-forward example.
- `part_c/research_note.pdf` - hypothesis, data quality, method, results and verdict.
- `part_c/data/` - the 2012–2025 index data snapshot used in the analysis.
- `part_c/results/` - Part C performance metrics, data-quality checks, equity curve and daily results.

## Setup

Use Python 3.10 or newer. From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate  # Windows PowerShell: .\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Run

```bash
python part_b/backtest.py --trees 10 --max-test-rows 3  # installation check, not an assessment result
python part_b/backtest.py                              # full walk-forward run
python part_c/case_study.py                            # full Part C analysis
```

The full Part B run fits a 500-tree model on each test day and may take substantial time. It writes `part_b/part_b_results.csv`. A full Part B run was still in progress at repository preparation; no three-row smoke-test result is represented as a completed backtest. The bundled historical Nifty data was used in Part C and is not a fresh unseen Part B holdout. Index volume is often zero or unavailable, so Part B is illustrative and excludes rows with insufficient usable volume history. Results should be interpreted with these limitations.

Part C uses `part_c/data/` and overwrites generated files in `part_c/results/` when rerun. Its frozen rule and data limitations are documented in `part_c/frozen_rule.txt` and `part_c/README.md`. In the 2022–2025 evaluation, the fixed strategy had a net Sharpe of approximately -1.12 and maximum drawdown of 33.3%. A few individual later-period price rows were seen during source discovery before the rule was frozen; no later-period strategy performance was inspected before the freeze. Index returns are a proxy rather than fills in a tradable instrument.

The data snapshot originates from the public [Indian Market Historical Data repository](https://github.com/aswinv90/indian-market-historical-data/tree/main/data/INDICES), which distributes Yahoo Finance index history. See the Part C note for gaps, volume quality, and cost assumptions.
