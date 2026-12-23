# PrO-SA: Stochastic Approximation algorithm for computing Predictively Oriented Posteriors

## Setup

```bash
uv sync
```

## Run Experiments

```bash
# Job 1: Theophylline
.venv/bin/python scripts/final_experiments/job1_theoph.py --seeds 10..19 --out-dir results/final_suite/job1_theoph

# Job 2: Roll-Call (106th U.S. Congress)
.venv/bin/python scripts/final_experiments/job2_senate.py --seeds 0..9 --out-dir results/final_suite/job2_senate

# Job 3: MovieLens-1M
XLA_FLAGS="" .venv/bin/python scripts/final_experiments/job3_movielens.py --seeds 0..9 --out-dir results/final_suite/job3_movielens
```
