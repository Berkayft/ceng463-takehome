"""Global configuration: paths, seed, split fractions and feature policy.

Every script imports from here so that the split, the feature set and the
random seed are identical across Questions 1, 2, 4 and 5.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# ---------------------------------------------------------------- data
DATA_RAW = ROOT / "data" / "raw" / "hotels.csv"
DATA_URL = (
    "https://raw.githubusercontent.com/rfordatascience/tidytuesday/master/"
    "data/2020/2020-02-11/hotels.csv"
)
DATA_SHA256 = "7c2ae42a7353905ea136e5c2287f17c92c5435826598bfbb8491c6f0c7b1fc06"

# ---------------------------------------------------------------- outputs
RESULTS = ROOT / "results"
TABLES = RESULTS / "tables"
FIGURES = RESULTS / "figures"
SPLITS = RESULTS / "splits"
SPLIT_FILE = SPLITS / "split_seed42.csv"

# ---------------------------------------------------------------- protocol
SEED = 42
TARGET = "is_canceled"
TEST_FRAC = 0.20   # fraction of the cleaned data held out as the untouched test set
VAL_FRAC = 0.20    # fraction of the cleaned data used as the validation set
CV_FOLDS = 5       # stratified folds inside the training partition
PRIMARY_METRIC = "f1_macro"

# Categories seen fewer than this many times in the *training* data are
# merged into one "infrequent" level by the encoders (fit on training only).
MIN_CAT_FREQ = 20

# ---------------------------------------------------------------- feature policy
# Columns removed because they are determined by, or recorded after, the
# outcome we want to predict. Evidence for each is produced by Q1.
LEAKAGE_EXCLUDED = {
    "reservation_status": "Final booking status; Canceled/No-Show is the target itself.",
    "reservation_status_date": "Date of the final status; only known after the outcome.",
    "assigned_room_type": "Room assigned at check-in; only meaningful for guests who arrive.",
    "required_car_parking_spaces": "No booking with >0 spaces was ever cancelled; "
                                   "consistent with being recorded at arrival.",
}

# Columns kept out of the model for non-leakage reasons.
OTHER_EXCLUDED = {
    "arrival_date_year": "Calendar year does not recur at deployment time; "
                         "used only for temporal analyses.",
}

NUMERIC_FEATURES = [
    "lead_time",
    "arrival_date_week_number",
    "arrival_date_day_of_month",
    "stays_in_weekend_nights",
    "stays_in_week_nights",
    "adults",
    "children",
    "babies",
    "is_repeated_guest",
    "previous_cancellations",
    "previous_bookings_not_canceled",
    "booking_changes",
    "days_in_waiting_list",
    "adr",
    "total_of_special_requests",
]

CATEGORICAL_FEATURES = [
    "hotel",
    "arrival_date_month",
    "meal",
    "country",
    "market_segment",
    "distribution_channel",
    "reserved_room_type",
    "deposit_type",
    "agent",
    "company",
    "customer_type",
]

# Kept as features, but updated until check-in/cancellation in this dataset,
# so their values at prediction time may differ (residual threat to validity).
RESIDUAL_RISK_FEATURES = [
    "booking_changes",
    "days_in_waiting_list",
    "total_of_special_requests",
    "country",
]

FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# Numeric features that are small non-negative counts or flags. Quantile bins
# collapse them (most values are 0), so one Naive Bayes representation keeps
# their values as categories instead, capped at COUNT_CAP ("3 or more").
COUNT_FEATURES = [
    "adults",
    "children",
    "babies",
    "is_repeated_guest",
    "previous_cancellations",
    "previous_bookings_not_canceled",
    "booking_changes",
    "days_in_waiting_list",
    "total_of_special_requests",
]
CONTINUOUS_FEATURES = [c for c in NUMERIC_FEATURES if c not in COUNT_FEATURES]
COUNT_CAP = 3

MONTHS = [
    "January", "February", "March", "April", "May", "June", "July",
    "August", "September", "October", "November", "December",
]

# ---------------------------------------------------------------- Q3 regression data
SC_DIR = ROOT / "data" / "raw" / "superconductivity"
SC_URL = "https://archive.ics.uci.edu/static/public/464/superconductivty+data.zip"
SC_SHA256 = {
    "train.csv": "4dfb6e3a1f6ffd969e5a5e42f093c4800d1e2a6c8b1e309f8fcd9f23d86952f3",
    "unique_m.csv": "b68ae6b55ea8581eff8b1ffba073a899db7e2d2f7f3b781bb0802f643f51e5f7",
}
SC_TARGET = "critical_temp"
SC_SPLIT_FILE = SPLITS / "q3_split_seed42.csv"
