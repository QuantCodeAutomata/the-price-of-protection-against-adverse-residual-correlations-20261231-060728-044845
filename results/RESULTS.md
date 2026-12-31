# The Price of Protection Against Adverse Residual Correlations — replication results

Paper: William S. Smyth, *The Price of Protection Against Adverse Residual Correlations*
(School of Computing, Engineering and Intelligent Systems, Ulster University). The paper
states no publication year and links no code or data.

All equity experiments run the paper's full configuration: daily returns from 22 December
2000 to 22 December 2025 (6,286 sessions), 263 decisions from 23 December 2002 to
19 November 2025, two groups of ten stocks, a 120-return estimation window and a 150% gross
limit. Numbers come from the files in this directory.

**Verdicts.** *reproduced*: within 10% of the paper's value with the same sign (or inside
the paper's range) and the qualitative statement holds; *not reproduced*: opposite sign, a
difference above 50%, outside a stated range, or a qualitative statement or exact count
that fails; *partially reproduced*: anything else. Values near zero are compared with the
dispersion or the rounding the paper reports.

## Data used

The paper does not name its data vendor. This replication uses dividend-adjusted daily
closes from the QuantX Dataloader (Massive, with its Yahoo backstop for long histories) and
index membership from the constituent history of <https://github.com/fja05680/sp500>.
Of 1,024 securities in the panel, 514 series come from Yahoo and 510 from Massive
(`data_securities.csv` lists the source of each).

| Quantity (Section S4.1) | Paper | Here | Verdict |
|---|---|---|---|
| Trading sessions | 6,286 | 6,286 | reproduced |
| Decisions, first and last date | 263, 23 Dec 2002 – 19 Nov 2025 | same | reproduced |
| Securities passing the return screen | 1,072 | 977 | reproduced |
| ... also meeting membership | 962 | 960 | reproduced |
| Distinct securities selected | 171 | 177 | reproduced |

## Numerical validation of the worst-case variance bound, sharp constant, equality condition and optimality condition on synthetic portfolios

The paper has no synthetic experiment; this checks its theoretical statements on 120 random
instances (3 to 20 assets) and 9,600 portfolios (`exp1_metrics.json`,
`exp1_checks_by_size.csv`, `exp1_sharp_constant.png`). No market data.

| Statement of the paper | Result | Verdict |
|---|---|---|
| B ≤ W ≤ U and η\* L² ≤ H ≤ L² (Theorem 1) | 0 violations; largest relative excess 2.8e-8 | reproduced |
| η\* is the sharp constant, η\* ≥ η₀ | smallest sampled H/L² − η\* = 1.1e-9; extremal portfolios attain η\* to 3.7e-9 | reproduced |
| Condition (10) holds exactly when W = U (Proposition 1) | 0 disagreements; condition holds at 4,272 portfolios | reproduced |
| Adverse matrix K\* of rank at most three attains the bound | admissible at 4,272 of 4,272; rank ≤ 2; attainment error ≤ 1.7e-16 | reproduced |
| Unrestricted maximum condition (11) | 0 disagreements on 4,800 portfolios | reproduced |
| Test (27) passing implies the bound-based portfolio is exactly optimal (Theorem 2) | passed 227 times, largest value gap 1.6e-6; failed 133 times, gap up to 0.128 | reproduced |

## Four-stock example with fixed signal exposure: comparing the price of protection under reallocation and gross tightening

Section 5, Table 1 and supplementary S3 (`exp2_table1.csv`, `exp2_metrics.json`,
`exp2_added_constraint.csv`, `exp2_added_constraint_metrics.json`,
`exp2_price_curves.png`). All inputs are given by the paper.

| Quantity | Paper | Here | Verdict |
|---|---|---|---|
| Starting holdings | (0.83984, 0.13984, 0.27033, −0.25000) | (0.83984, 0.13984, 0.27033, −0.25000) | reproduced |
| Starting B, W | 0.966233, 1.641484 | 0.966233, 1.641484 | reproduced |
| Reallocation holdings | (0.84256, 0.14256, 0.26489, −0.25000) | (0.84256, 0.14256, 0.26489, −0.25000) | reproduced |
| Reallocation price (%) | 0.00785 | 0.00785 | reproduced |
| Gross tightening holdings | (0.84162, 0.14162, 0.26230, −0.24554) | (0.84162, 0.14162, 0.26230, −0.24554) | reproduced |
| Gross tightening gross, price (%) | 1.49107, 1.02550 | 1.49107, 1.02550 | reproduced |
| Price ratio | about 130 | 130.7 | reproduced |
| M, μ, χ | 3.5734, 1.0623, 1.8900 | 3.5734, 1.0623, 1.8900 | reproduced |
| Predicted prices (%) | 0.00780, 0.955 | 0.00780, 0.955 | reproduced |
| Multiplier predicted, computed | 0.00919, 0.00927 | 0.00919, 0.00927 | reproduced |
| Largest reduction, gross tightening (%), price (%) | 8.73, 20.86 | 8.73, 20.86 | reproduced |
| ... its gross limit, W, B | 1243/900, 2730529/1822500, 2128249/1822500 | 1.381111, 1.498233, 1.167764 | reproduced |
| Reallocation price at the same reduction (%) | 0.63 | 0.63 | reproduced |
| Reallocation largest reduction (%), at t | 15.32, 16/15 | 15.32, 1.0667 | reproduced |
| With x₁ + x₂ = t₀(1.50): B_g, W_g | −1.06233, 0.68455 | −1.06233, 0.68455 | reproduced |
| ... critical cone, M | {0}, 0 | {0}, 0 | reproduced |
| ... linear price coefficient and largest multiplier | 1.55186 | 1.55186 | reproduced |
| ... both policies follow the same local path | yes | holdings differ by at most 2.7e-10 | reproduced |

## Equity application: how much protection reallocation, gross tightening and a move towards the index can deliver, and what each costs

Sections 6.1–6.3 (`exp3_counts.csv`, `exp3_routes.csv`, `exp3_table2_prices.csv`,
`exp3_decomposition.json`, `exp3_figure1_counts.png`). Entries are paper / here.

**Decisions meeting each requirement** (Figure 1, Table S2)

| Required reduction | Reallocation | Towards the index | Gross tightening | Median price of reallocation (%) |
|---|---|---|---|---|
| 10% | 263 / 263 reproduced | 263 / 263 reproduced | 255 / 255 reproduced | 1.41 / 1.39 reproduced |
| 30% | 259 / 259 reproduced | 237 / 239 reproduced | 207 / 206 reproduced | 14.40 / 14.01 reproduced |
| 50% | 209 / 210 reproduced | 159 / 155 reproduced | 18 / 28 **not reproduced** | 43.29 / 46.55 reproduced |
| 70% | 56 / 59 reproduced | 21 / 20 reproduced | 0 / 0 reproduced | 66.90 / 84.01 partially reproduced |

**Prices at the 50% requirement** (Table 2)

| Alternative | Decisions | Reallocation (%) | Alternative (%) | Verdict |
|---|---|---|---|---|
| Towards the index | 159 / 155 | 27.46 / 32.92 | 41.27 / 50.97 | partially reproduced |
| Gross tightening | 18 / 28 | 25.40 / 38.35 | 39.34 / 47.36 | not reproduced |
| Cheaper of the two | 162 / 160 | 28.20 / 34.81 | 41.31 / 49.37 | partially reproduced |
| All reallocation successes | 209 / 210 | 43.29 / 46.55 | – | reproduced |

| Statement | Paper | Here | Verdict |
|---|---|---|---|
| Reallocation is cheaper than every available alternative | every decision | every decision | reproduced |
| Median saving against the cheaper alternative (%) | 27.20 | 26.31 | reproduced |
| Median price difference (percentage points) | 9.44 | 10.50 | partially reproduced |
| Minimum price difference (percentage points) | 0.51 | 0.52 | reproduced |

**Choice between gross tightening and the move towards the index** (Table S4)

| Reduction | Both routes | Index only | Gross only | At least one | Reallocation alone | Median saving (%) | Verdict |
|---|---|---|---|---|---|---|---|
| 10% | 255 / 255 | 8 / 8 | 0 / 0 | 263 / 263 | 0 / 0 | 44.23 / 41.76 | reproduced |
| 30% | 201 / 202 | 36 / 37 | 6 / 4 | 243 / 243 | 16 / 16 | 22.69 / 22.83 | partially reproduced (gross only) |
| 50% | 15 / 23 | 144 / 132 | 3 / 5 | 162 / 160 | 47 / 50 | 27.20 / 26.31 | not reproduced (both routes, gross only) |
| 70% | 0 / 0 | 21 / 20 | 0 / 0 | 21 / 20 | 35 / 39 | 20.53 / 19.95 | partially reproduced (reallocation alone) |

**Source of the stress reduction** (50% requirement)

| Quantity | Paper | Here | Verdict |
|---|---|---|---|
| Index term higher after reallocation | all 209 | all 210 | reproduced |
| Median beta before → after | 0.34 → 0.51 | 0.29 → 0.45 | partially reproduced |
| Median fall of H (%) | 62 | 60.4 | reproduced |
| Smallest fall of H (%) | 53 | 53.2 | reproduced |

**Coverage check** (`exp3_coverage_check.csv`, run with `python -m exp.exp3 --coverage-check`).
The data hold no bars before September 2003 for most names that were later delisted, so at
the first decision only 49% of index members have returns (median over decisions 99.6%).
To measure the effect of such gaps, decisions from 2006 (complete selection windows) were
repeated using only securities still listed at the end of the panel:

| Sample, decisions from 2006 | Eligible share (%) | Successes at 30%: R / G | Successes at 50%: R / G | Median reallocation price at 50% (%) |
|---|---|---|---|---|
| All members | 98.0 | 224 / 171 | 175 / 7 | 47.87 |
| Survivors only | 77.4 | 224 / 182 | 179 / 15 | 52.68 |

Dropping delisted names raises the number of decisions at which gross tightening succeeds.
21 of the 28 successes at 50% occur before 2006, where coverage is lowest. Incomplete
coverage of delisted names therefore contributes to the excess of gross-tightening
successes; its exact size in the early decisions cannot be measured without the missing
series. The causes of the higher median prices and the lower median betas were not
identified.

## Equity application: accuracy of the weighted-median bound, feasibility screening by the two bounds, verification of the optimality condition, and leading-term predictions of small-reduction prices

Sections 6.4–6.5 and supplementary S5 (`exp4_bound_accuracy.json`,
`exp4_table_s3_screening.csv`, `exp4_table_s5_optimality.csv`,
`exp4_table3_small_reductions.csv`, `exp4_small_reduction_metrics.json`).

**Bound accuracy**

| Quantity | Paper | Here | Verdict |
|---|---|---|---|
| η\* median, minimum | 0.9937, 0.9639 | 0.9935, 0.9640 | reproduced |
| Excess of U over W at x₀: median, maximum (%) | 0.029, 0.83 | 0.028, 0.86 | reproduced |
| Starting portfolios with U = W | 96 | 94 (Proposition 1 and numerics agree at all 263) | reproduced |

**Screening with the two bounds** (Table S3; can be met / cannot be met / undecided)

| Reduction | Paper | Here | Verdict |
|---|---|---|---|
| 10% | 263 / 0 / 0 | 263 / 0 / 0 | reproduced |
| 30% | 259 / 4 / 0 | 259 / 4 / 0 | reproduced |
| 50% | 209 / 54 / 0 | 210 / 53 / 0 | reproduced |
| 70% | 56 / 207 / 0 | 59 / 203 / 1 | partially reproduced |
| All 1,052 comparisons settled by the bounds | yes | 1,051; one undecided | not reproduced |

The bounds never contradict the exact programme. The undecided case is the 70% limit on
16 April 2004: the minimum of U equals the exact minimum, 0.55% above the limit, while the
minimum of J is 0.66% below it (η₀ = 0.981). The paper reports that no limit in its sample
lies within 0.07% of the minimum that decides it and that the two minima differ by at most
2.2%, so this is a property of the selected stocks on that date.

**Optimality condition at the 50% requirement** (Table S5)

| Quantity | Paper | Here | Verdict |
|---|---|---|---|
| Verified / requirement met | 209 / 209 | 210 / 210 (all three models) | reproduced |
| Largest price difference, reference (pp) | 2.69e-5 | 2.91e-5 | reproduced |
| ... estimated shrinkage, sample (pp) | 1.01e-5, 4.32e-7 | 2.3e-7, 6.8e-7 | reproduced (both near zero) |
| Tied stocks: minimum, median, maximum | 3, 9, 18 | 3, 9, 18 | reproduced |
| Stationarity and balance residuals | below 2e-13 | at most 3.4e-18, 3.5e-17 | reproduced |
| Relative stress-limit residual | below 1e-14 | at most 2.6e-15 | reproduced |
| Smallest margin ρ | 0.0051 | 0.0036 (positive) | partially reproduced |

Decisions at which the condition is verified at 10% / 30% / 50% / 70% (Table S2):
paper 188 / 242 / 209 / 56, here 189 / 241 / 210 / 58 — reproduced.

**Small reductions** (Table 3 and Table S6; paper / here). Binding limit: 183 / 177
decisions; slack limit: 80 / 86 (reproduced). Median κ: 0.0937 / 0.0883 (reproduced).

| Case | Reallocation price (%) | Tightening price (%) | Predicted ratio | Solved ratio | Median error (%) | Verdict |
|---|---|---|---|---|---|---|
| Binding, 0.10% | 0.0003491 / 0.0003569 | 0.032185 / 0.030582 | 93.745 / 88.265 | 93.796 / 84.785 | 0.156 / 0.157 | reproduced |
| Binding, 0.03% | 0.0000317 / 0.0000321 | 0.009643 / 0.009165 | 312.483 / 294.216 | 312.533 / 281.821 | 0.043 / 0.040 | reproduced |
| Slack, 0.10% | 0.0000935 / 0.0000884 | 0.000222 / 0.000222 | 2.240 / 2.242 | 2.234 / 2.243 | 0.033 / 0.037 | reproduced |
| Slack, 0.03% | 0.0000084 / 0.0000079 | 0.000020 / 0.000020 | 2.240 / 2.242 | 2.236 / 2.242 | 0.009 / 0.018 | reproduced |

| Error distribution (Table S6) | 90th percentile (%) | Below 1% / above 10% | Verdict |
|---|---|---|---|
| Binding, 0.10% | 2.864 / 2.936 | 148, 8 / 144, 11 | partially reproduced (count above 10%) |
| Binding, 0.03% | 0.654 / 0.666 | 172, 1 / 164, 2 | not reproduced (count above 10%); cause not identified |
| Slack, 0.10% | 0.894 / 0.902 | 72, 4 / 77, 4 | reproduced |
| Slack, 0.03% | 0.075 / 0.186 | 78, 1 / 83, 1 | not reproduced (90th percentile); cause not identified |

Price scaling from r₀ = 0.10% to 0.03%: tightening with a binding limit falls to 0.300 of
its former value (paper: about three tenths), reallocation to 0.090 (about nine
hundredths), and both fall to 0.090 with a slack limit — reproduced.

## Equity application: realised risk after protection and the price of the stress limit under three fitted models

Section 6.6, Table 4 and Table S7 (`exp5_starting_portfolios.json`,
`exp5_reference_model.json`, `exp5_table4_models.csv`, `exp5_table_s7_by_size.csv`,
`exp5_compliant_comparison.json`). Returns over the following 22 sessions are complete for
258 decisions (paper: 257), of which 207 meet the 50% requirement (paper: 205).

| Quantity | Paper | Here | Verdict |
|---|---|---|---|
| Fitted / worst-case / realised volatility at x₀ (%) | 11.5 / 28.4 / 28.4 | 11.0 / 27.6 / 27.6 | reproduced |
| Realised variance above fitted | 197 of 205 | 200 of 207 | reproduced |
| Median realised-to-fitted, realised-to-worst-case volatility | 2.3, 0.79 | 2.39, 0.77 | reproduced |
| Realised volatility at the limit (%) | 23.6 | 23.0 | reproduced |
| Change in realised variance (%) and 95% interval | −30.64 [−36.11, −27.30] | −30.59 [−36.64, −27.62] | reproduced |
| Decisions with lower realised variance | 192 of 205 | 193 of 207 | reproduced |
| Median reduction across decisions (%) | 36.5 | 36.0 | reproduced |
| Reduction over all complete decisions (%) | 24.70 | 24.19 | reproduced |

**Table 4** (paper / here)

| Fitted model | Median price (%) | Volatility before (%) | At the limit (%) | Change in realised variance (%) | 95% interval | Verdict |
|---|---|---|---|---|---|---|
| Reference | 42.97 / 46.50 | 28.39 / 27.56 | 23.64 / 22.96 | −30.64 / −30.59 | [−36.11, −27.30] / [−36.64, −27.62] | reproduced |
| Estimated shrinkage | 9.66 / 9.26 | 20.67 / 20.21 | 21.32 / 20.78 | 6.36 / 5.73 | [−0.75, 12.45] / [−1.72, 11.86] | reproduced |
| Sample covariance | 10.73 / 10.72 | 20.70 / 20.26 | 21.37 / 20.84 | 6.63 / 5.82 | [−0.11, 12.59] / [−1.08, 11.60] | partially reproduced (change) |

The unconstrained portfolios of the estimated-shrinkage and sample models exceed the limit
at all 207 decisions, by median factors of 2.30 and 2.34 (paper: all 205, 2.28 and 2.32) —
reproduced. Among limit-compliant portfolios the estimated-shrinkage model's realised
variance is 18.09% below the reference model's (paper 18.69%, reproduced), with interval
[5.69, 25.23] (paper [6.96, 25.66], partially reproduced).

**Realised-variance reduction by size of required reduction** (Table S7; paper / here)

| Required reduction | Requirement met | Lower variance | On those decisions (%) | On the common decisions (%) | Over all complete decisions (%) | Verdict |
|---|---|---|---|---|---|---|
| 10% | 257 / 258 | 228 / 230 | 5.61 / 4.80 | 6.68 / 6.06 | 5.61 / 4.80 | partially reproduced |
| 30% | 253 / 254 | 237 / 236 | 16.72 / 16.16 | 19.81 / 18.93 | 16.19 / 15.63 | reproduced |
| 50% | 205 / 207 | 192 / 193 | 30.64 / 30.59 | 31.95 / 30.68 | 24.70 / 24.19 | reproduced |
| 70% | 56 / 59 | 52 / 52 | 38.99 / 37.67 | 38.99 / 37.67 | 7.64 / 6.91 | reproduced |

The common decisions are those at which all four requirements are met (paper 56, here 59).
The reduction increases with the protection required, as in the paper.

## Deviations from the paper

- **Data.** The paper does not name its vendor. Closes come from the QuantX Dataloader
  (Massive, with a Yahoo backstop), membership from the fja05680/sp500 constituent history;
  returns are simple changes of dividend-adjusted closes.
- **Source check.** A Yahoo series is used only if it agrees with the Massive series of the
  same security on their common dates (median absolute return difference at most 0.002 and
  at least 95% of days within 0.01); 10 Yahoo series failed this and the Massive series is
  used instead.
- **Missing securities.** 81 membership intervals (80 tickers) have no usable data
  (`data_skipped.csv`).
  - No bars for the security in the period: AGC, AHP, AL, AZA, BGG, BVSN, CCR, CEFT, CEN,
    CGP, CHV, CIT, CMB, CMCSK, COC, COC.B, CPQ, CS, ENE, EPG, FSR, FTU, GPU, GX, HI, HM,
    HRC, HWP, IMNX, KM, LDG, MDR, MEA, MEE, MERQ, N, NMK, NT, OAT, OK, PALM, PCH, PDG, PHA,
    RATL, RD, RGBK, RTN.B, SAPE, SV, TMPW, TOS, TRW, TWX, UN, VTSS, WCOM, WLL.
  - Yahoo history that cannot be tied to the index member (no Massive record of the
    security): ABX, ADPT, AMR, BMCS, CNC, CNS, CNXT, FMC, H, MIR, NSI, OKE, P, RAL, REI,
    SUB, TKR, TX, U, UK, USB, W.
- **Early coverage.** Delisted names mostly start in September 2003, so early decisions
  choose from fewer stocks (237 eligible at the first decision, median 490).
- **Tie order.** The paper breaks selection ties by the order of stocks in its input file,
  which it does not describe; here securities are ordered by their latest ticker.
- **Six incomplete records.** The paper excludes six decisions from realised-risk results
  (Table S1); with the data used here five decisions are incomplete.
- **Numerics.** Programmes are solved with the Clarabel interior-point solver. A stress
  limit counts as met within a relative excess of 1e-7 (the accuracy reported in
  Section S4.4). Solver tolerances and the thresholds for ties, zero positions and the
  optimality residuals are not specified in the paper (`src/config.py`).
- **Bootstrap seed and synthetic design.** The paper specifies neither a random seed nor a
  synthetic experiment; both are set in `src/config.py`.

- **Material gaps to the paper.**
  - Gross tightening at the 50% requirement: 28 successes against 18, median reallocation
    price on them 38.35% against 25.40%, and 23 and 5 decisions in the "both routes" and
    "gross only" cells of Table S4 against 15 and 3 (at 30%, 4 "gross only" decisions
    against 6 are only a partial match). Incomplete coverage of delisted names contributes
    (coverage check above); its full effect was not identified.
  - One of 1,052 feasibility comparisons is not settled by the two bounds (70% requirement,
    16 April 2004); the minimum of U equals the exact minimum there, so the gap comes from
    the selected stocks on that date.
  - Table S6: the 90th percentile of the error with a slack limit at 0.03% and the count of
    errors above 10% with a binding limit at 0.03%; the cause was not identified.

## Not reproduced

- Table S1 (the list of decision dates without complete subsequent returns): only the number
  of such decisions is reported here.
- Table S8 (Table 4 with estimation windows of 60 and 30 sessions), Table S9 (three baskets
  under the 50% requirement) and Table S10 (other gross limits): these supplementary
  robustness variations change the estimation window, the basket construction or the
  mandate; the repository covers the headline configuration of Sections 6.1–6.6 only.
