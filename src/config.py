"""Experiment parameters. Sources refer to the sections and equations of the paper."""

# ---------------------------------------------------------------- equity data
# First daily return of the panel (Section S4.1).
PANEL_START = "2000-12-22"
# Last daily return of the panel (Section S4.1).
PANEL_END = "2025-12-22"
# Close needed for the first return: the session before PANEL_START.
PRICE_START = "2000-12-21"
# Trading sessions of the return panel, count (Section S4.1).
PAPER_SESSIONS = 6286

# ---------------------------------------------------------------- calendar and selection
# Sessions between decisions, trading days (Section 6.1).
DECISION_STEP = 22
# Number of decisions, count (Section 6.1).
PAPER_DECISIONS = 263
# First decision date (Section 6.1).
PAPER_FIRST_DECISION = "2002-12-23"
# Last decision date (Section 6.1).
PAPER_LAST_DECISION = "2025-11-19"
# Consecutive valid returns required for eligibility and used for selection (Section S4.1).
SELECTION_WINDOW = 500
# Returns larger than this in absolute value are invalid, decimal (Section S4.1).
MAX_ABS_RETURN = 10.0
# Window of the recent-variance screen, days (Section S4.1).
VARIANCE_SCREEN_WINDOW = 22
# Minimum variance (divisor = window) of the screen window, decimal^2 (Section S4.1).
VARIANCE_SCREEN_MIN = 1e-14
# Stocks in each group, count (Section S4.2).
GROUP_SIZE = 10
# The second group is chosen among ceil(n / this) least correlated stocks (Section S4.2).
SECOND_GROUP_DIVISOR = 5

# ---------------------------------------------------------------- model and mandate
# Returns used to fit the covariance model, trading days (Section 6.1).
TRAINING_WINDOW = 120
# Gross limit of the mandate, sum of absolute weights (Section 6.1).
GROSS_LIMIT = 1.5
# Shrinkage intensity of the reference model (Section S4.3).
REFERENCE_SHRINKAGE = 1.0

# ---------------------------------------------------------------- numerics
# Gap and feasibility tolerance of the interior-point solver (not specified in the paper).
SOLVER_TOL = 1e-10
# Weights below this magnitude are zero positions of a QP solution (not specified in the paper).
ZERO_WEIGHT_TOL = 1e-7
# |x_i - z a_i| below this value marks a tie at the weighted median (not specified in the paper).
TIE_TOL = 1e-9
# Relative excess of a stress value over its limit still counted as meeting it (Section S4.4).
STRESS_REL_TOL = 1e-7
# Residual below which the optimality condition is accepted (not specified in the paper).
CONDITION_TOL = 1e-7
# Resolution of the saved figures, dots per inch (not specified in the paper).
FIGURE_DPI = 150
# Worker processes over which the decisions are distributed, count (not specified in the paper).
WORKERS = 4

# ---------------------------------------------------------------- exp_3 (Sections 6.1-6.3)
# Required proportional reductions of worst-case variance (Section 6.2).
REQUIRED_REDUCTIONS = (0.10, 0.30, 0.50, 0.70)
# Reduction at which prices are compared (Section 6.3).
HEADLINE_REDUCTION = 0.50

# First decision year whose 500-return selection window lies wholly inside the coverage of
# delisted securities (from September 2003); used by the coverage check only (not in the paper).
COVERAGE_SPLIT_DATE = "2006-01-01"

# ---------------------------------------------------------------- exp_4 (Sections 6.4-6.5)
# Small proportional reductions of the leading-term comparison (Table 3).
SMALL_REDUCTIONS = (0.001, 0.0003)
# Step of the one-sided difference used to check slopes (not specified in the paper).
SLOPE_STEP = 1e-6

# ---------------------------------------------------------------- exp_5 (Section 6.6)
# Sessions after a decision over which realised variance is measured (Section S4.5).
REALISED_WINDOW = 22
# Trading days per year used to annualise volatility (Section S4.5).
ANNUALISATION_DAYS = 252
# Length of the circular bootstrap blocks, decisions (Section S4.5).
BOOTSTRAP_BLOCK = 24
# Bootstrap draws, count (Section S4.5).
BOOTSTRAP_DRAWS = 10_000
# Percentiles of the reported interval (Section S4.5).
BOOTSTRAP_PERCENTILES = (2.5, 97.5)
# Random seed of the bootstrap (not specified in the paper).
BOOTSTRAP_SEED = 20250101

# ---------------------------------------------------------------- exp_1 (synthetic checks)
# Random seed of the synthetic instances (not specified in the paper).
SYNTHETIC_SEED = 12345
# Numbers of assets of the synthetic instances (not specified in the paper).
SYNTHETIC_SIZES = (3, 4, 5, 8, 12, 20)
# Instances per size, count (not specified in the paper).
SYNTHETIC_INSTANCES = 20
# Random portfolios per instance in the inequality battery (not specified in the paper).
SYNTHETIC_PORTFOLIOS = 40
# Gross limit of the synthetic mandate, sum of absolute weights (Section 6.1 value).
SYNTHETIC_GROSS_LIMIT = 1.5
# Penalty weights theta of the Theorem 2 test (not specified in the paper).
SYNTHETIC_THETAS = (0.1, 0.5, 0.9)
# Relative tolerance of the inequality checks (not specified in the paper).
INEQUALITY_TOL = 1e-6
# Equality W = U is certified when the adverse matrix K* attains L^2 within this
# relative error (not specified in the paper).
ATTAINMENT_TOL = 1e-9
# Strict inequality W < U is certified when an exactly feasible dual point of (28)
# lies below L^2 by this relative amount (not specified in the paper).
STRICT_GAP_TOL = 1e-12
# Accuracy to which test (27) must be met at a solver solution (not specified in the paper).
SYNTHETIC_KKT_TOL = 1e-5

# ---------------------------------------------------------------- exp_2 (Section 5, S3)
# Number of stocks (Section 5).
FOUR_STOCK_N = 4
# Index weights (Section 5).
FOUR_STOCK_INDEX_WEIGHT = 0.25
# Residual volatility of every stock (Section 5).
FOUR_STOCK_RESIDUAL_VOL = 1.0
# Index variance (Section 5).
FOUR_STOCK_INDEX_VARIANCE = 9.0
# Betas (Section 5).
FOUR_STOCK_BETAS = (0.5, 0.5, 0.75, 2.25)
# Signal direction whose exposure is fixed (Section 5).
FOUR_STOCK_SIGNAL = (1.0, -1.0, 0.0, 0.0)
# Fixed signal exposure x1 - x2 (Section 5).
FOUR_STOCK_SIGNAL_EXPOSURE = 0.70
# Gross limit of the four-stock mandate (Section 5).
FOUR_STOCK_GROSS_LIMIT = 1.5
# Proportional reduction of worst-case variance (Section 5).
FOUR_STOCK_REDUCTION = 0.01
# Points of the price curves up to the largest reduction of gross tightening (figure only).
FOUR_STOCK_CURVE_POINTS = 30
# Small reduction used to check the linear price of the added constraint (not specified).
FOUR_STOCK_SLOPE_REDUCTION = 1e-4
