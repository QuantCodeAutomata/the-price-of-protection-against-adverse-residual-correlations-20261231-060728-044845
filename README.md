# The Price of Protection Against Adverse Residual Correlations

Replication of the paper by William S. Smyth (School of Computing, Engineering and
Intelligent Systems, Ulster University). The paper links no code or data.

The paper studies the protection of a minimum-variance portfolio against residual
correlations that turn out worse than estimated. It gives a sorting-based bound `U` on the
exact worst-case variance `W`, the sharp constant of that bound, a condition under which a
portfolio chosen with the bound is exactly optimal, and compares the price of protection
under reallocation, gross tightening and a move towards the index.

| Script | Content | Paper |
|---|---|---|
| `exp.exp1` | Synthetic checks of the bound, the sharp constant, the equality condition and the optimality condition | Proposition 1, Theorems 1 and 2 |
| `exp.exp2` | Four-stock example with a fixed signal exposure | Section 5, supplementary S3, Table 1 |
| `exp.exp3` | S&P 500 application: reach and price of the three policies | Sections 6.1-6.3, Figure 1, Table 2, Tables S2 and S4 |
| `exp.exp4` | Accuracy of the bound, feasibility screening, optimality condition, small reductions | Sections 6.4-6.5, Table 3, Tables S3, S5 and S6 |
| `exp.exp5` | Realised variance under three fitted models | Section 6.6, Table 4, Table S7 |

Results, the comparison with the paper and the deviations are in
[`results/RESULTS.md`](results/RESULTS.md).

## Setup

Python 3.12.

```bash
pip install -r requirements.txt
cp .env.example .env   # fill in both keys
```

## Tests

```bash
python -m pytest                        # all tests
python -m pytest -m "not market_data"   # without API keys
```

## Experiments

Run from the repository root:

```bash
python -m exp.exp1
python -m exp.exp2
python -m exp.exp3
python -m exp.exp4
python -m exp.exp5
python -m exp.exp3 --coverage-check   # sensitivity to the coverage of index members
```

or `./reproduce.sh`, which runs the tests, the five experiments and the coverage check. Every experiment
runs the paper's full configuration (all 263 decisions for `exp3`-`exp5`); there is no
reduced mode. Each run overwrites its files in `results/`; the numbers and verdicts in
`results/RESULTS.md` are maintained by hand.

## Data

`exp1` and `exp2` need no market data. `exp3`-`exp5` use daily dividend-adjusted closes of
S&P 500 members from 22 December 2000 to 22 December 2025, loaded through the QuantX
Dataloader (with its Yahoo backstop for long histories), and point-in-time index membership
from the constituent history of <https://github.com/fja05680/sp500> pinned to one commit.
The first download takes about a quarter of an hour; downloads are cached in the system's
temporary directory, outside the repository.

## Layout

- `src/` model, worst-case variance, mandates, policies, application and reporting code;
  all parameters are in `src/config.py`
- `data/` market-data loader and synthetic-instance generator
- `exp/` experiment scripts
- `tests/` pytest suite
- `results/` aggregate tables, metrics and figures
