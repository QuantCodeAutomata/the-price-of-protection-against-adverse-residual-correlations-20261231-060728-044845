# Guide for coding agents and contributors

Replication of William S. Smyth, *The Price of Protection Against Adverse Residual
Correlations*: the worst-case residual variance, the sorting-based bound, the optimality
condition, a four-stock example and an S&P 500 application.

## Layout

- `src/` library modules (flat); every parameter is a module-level variable in `src/config.py`
- `data/data_loader.py` the only market-data loader; `data/generate_synthetic.py` the only
  synthetic-data generator
- `exp/exp1.py` ... `exp/exp5.py` experiment scripts that call `src/`
- `tests/` pytest suite
- `results/` aggregate tables, metrics, figures and `RESULTS.md`

## Commands

Run everything from the repository root.

```bash
pip install -r requirements.txt
python -m pytest                        # all tests
python -m pytest -m "not market_data"   # tests that need no API keys
python -m exp.exp1                      # synthetic checks
python -m exp.exp2                      # four-stock example
python -m exp.exp3                      # application: policies and prices
python -m exp.exp4                      # application: bound, screening, small reductions
python -m exp.exp5                      # application: realised variance
python -m exp.exp3 --coverage-check     # sensitivity to the coverage of index members
./reproduce.sh                          # tests, experiments and coverage check
```

The experiment commands above run the paper's full configuration; there is no reduced mode
and no separate `--full` flag.

## Conventions

- Parameters only in `src/config.py`, each with its meaning, unit and source.
- Market data only through `data/data_loader.py`; synthetic data only through
  `data/generate_synthetic.py`.
- API keys only in an uncommitted `.env` (see `.env.example`).
- Downloaded data, caches and date-indexed series are never committed; caches live in the
  system's temporary directory.
- Unit tests use small or synthetic inputs. Tests on market data are marked `market_data`,
  use a reduced slice loaded once per session and are skipped without the API keys.
- A rerun overwrites the files in `results/`; the numbers and verdicts in
  `results/RESULTS.md` must be checked against the new files and updated by hand.
