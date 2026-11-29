# Importing essential libraries
import pandas as pd
import numpy as np
from pathlib import Path

# Introducing randomness
rng = np.random.default_rng(42)

# Setting directories
BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"

# Getting useful data 
units = pd.read_csv(RAW_DIR / "unit_registry.csv")
products = pd.read_csv(RAW_DIR / "product_master.csv")

# Formatting date from unit_registry
units["shipment_date"] = pd.to_datetime(units["shipment_date"])

DATA_CUTOFF = pd.Timestamp("2026-12-31")

# Simulating parameters
annual_failure_probability = {
    "MCB": 0.015,
    "MCCB": 0.020
}

claim_reporting_probability = 0.80
claim_approval_probability = 0.88

# Failure mode probabilities
failure_modes = {
    "MCB": [
        "Contact overheating",
        "Nuisance tripping",
        "Failure to trip",
        "Insulation degradation",
        "Mechanical failure",
        "Terminal connection problem"
    ],
    "MCCB": [
        "Contact overheating",
        "Nuisance tripping",
        "Failure to trip",
        "Insulation degradation",
        "Mechanical failure",
        "Terminal connection problem"
    ]
}

failure_mode_weights = {
    "MCB": [0.25, 0.20, 0.10, 0.15, 0.10, 0.20],
    "MCCB": [0.25, 0.15, 0.15, 0.15, 0.10, 0.20]
}

# Warranty Information

# Mapping the warranty months
warranty_lookup = products.set_index("product_id")["warranty_months"].to_dict()

# Adding warranty months in unit registry 
units["warranty_months"] = units["product_id"].map(warranty_lookup)

# Adding warranty last date in unit registry
units["warranty_end_date"] = (
    units["shipment_date"]
    + pd.to_timedelta(units["warranty_months"] * 30.44, unit="D")
)

# Adding an installation delay; a date after shipment date(installation date)
installation_delay = rng.integers(
    0,
    31,
    size=len(units)
)

units["installation_date"] = (
    units["shipment_date"]
    + pd.to_timedelta(installation_delay, unit="D")
)

units.to_csv(
    RAW_DIR / "unit_registry.csv",
    index=False
)

print("Unit registry updated with installation dates.")

# Selecting Problem Batch
mcb_batches = units.loc[
    units["family"] == "MCB",
    "batch_id"
].unique()

problem_batch = rng.choice(mcb_batches)

print("Simulated problem batch:", problem_batch)

# Risk Multipler -> Normal Batch = 1.0 x risk; Problem Batch = 3.0 x risk
units["batch_risk_multiplier"] = np.where(
    units["batch_id"] == problem_batch,
    3.0,
    1.0
)

# Calculating exposure period
units["exposure_end_date"] = units[["warranty_end_date"]].min(axis=1)

units["exposure_end_date"] = units["exposure_end_date"].where(
    units["exposure_end_date"] < DATA_CUTOFF, 
    DATA_CUTOFF
    )

units["exposure_days"] = (
    units["exposure_end_date"] - units["installation_date"]
).dt.days

units["exposure_days"] = units["exposure_days"].clip(lower=0)

units["exposure_years"] = units["exposure_days"] / 365.25

# Calculating failure probability 
units["base_annual_failure_probability"] = (
    units["family"].map(annual_failure_probability)
)

# Failure probability = base annual x exposure years x batch risk multiplier
units["failure_probability"] = (
    units["base_annual_failure_probability"]
    * units["exposure_years"]
    * units["batch_risk_multiplier"]
)

units["failure_probability"] = units[
    "failure_probability"
].clip(lower=0, upper=1)

print(units[[
    "unit_id",
    "family",
    "exposure_days",
    "batch_risk_multiplier",
    "failure_probability"
]].head())

# Simulating the failure events
random_draws = rng.random(len(units))

units["failed"] = (
    random_draws < units["failure_probability"]
)

failed_units = units.loc[
    units["failed"]
].copy()

print("Total units:", len(units))
print("Failed units:", len(failed_units))

# Assigning failure dates
failure_days_offset = rng.integers(
    1,
    failed_units["exposure_days"].to_numpy() + 1
)

failed_units["failure_date"] = (
    failed_units["installation_date"]
    + pd.to_timedelta(failure_days_offset, unit="D")
)

# Assigning failure modes
def assign_failure_mode(row):

    family = row["family"]

    weights = failure_mode_weights[family].copy()

    # Simulated issue increases contact-overheating failures
    if row["batch_id"] == problem_batch:
        weights = [0.45, 0.15, 0.08, 0.12, 0.08, 0.12]

    return rng.choice(
        failure_modes[family],
        p=weights
    )

failed_units["failure_mode"] = failed_units.apply(
    assign_failure_mode,
    axis=1
)

# Creating failure event table
failure_events = failed_units[[
    "unit_id",
    "sale_id",
    "product_id",
    "model",
    "family",
    "region",
    "batch_id",
    "shipment_date",
    "installation_date",
    "warranty_end_date",
    "failure_date",
    "failure_mode",
    "exposure_days",
    "batch_risk_multiplier"
]].copy()

failure_events["failure_age_days"] = (
    failure_events["failure_date"]
    - failure_events["installation_date"]
).dt.days

# Saving failure events file 
failure_events.to_csv(
    RAW_DIR / "failure_events.csv",
    index=False
)

print("Failure events exported.")

# Simulating claim reports
failure_events["reported"] = (
    rng.random(len(failure_events)) < claim_reporting_probability
)

reported_failures = failure_events.loc[failure_events["reported"]].copy()

# Reporting delay days: 1 to 45 days
reported_failures["reporting_delay_days"] = rng.integers(
    1,
    46,
    size=len(reported_failures)
)

reported_failures["claim_date"] = (
    reported_failures["failure_date"]
    + pd.to_timedelta(
        reported_failures["reporting_delay_days"],
        unit="D"
    )
)

# Exclude claims reported after the simulated data cutoff
reported_failures = reported_failures.loc[
    reported_failures["claim_date"] <= DATA_CUTOFF
].copy()

# Cost Assumptions
cost_by_failure_mode = {
    "Contact overheating": 4500,
    "Nuisance tripping": 1800,
    "Failure to trip": 6500,
    "Insulation degradation": 5000,
    "Mechanical failure": 3000,
    "Terminal connection problem": 2500
}

reported_failures["approved"] = (
    rng.random(len(reported_failures))
    < claim_approval_probability
)

reported_failures["claim_status"] = np.where(
    reported_failures["approved"],
    "Approved",
    "Rejected"
)

reported_failures["rejection_reason"] = np.where(
    reported_failures["approved"],
    None,
    rng.choice(
        [
            "Improper installation",
            "Damage not covered by warranty",
            "Insufficient evidence"
        ],
        size=len(reported_failures)
    )
)

# Simulating claim costs
reported_failures["estimated_cost"] = (
    reported_failures["failure_mode"]
    .map(cost_by_failure_mode)
)

# Cost variation around the assumed average
cost_multiplier = rng.uniform(
    0.80,
    1.25,
    size=len(reported_failures)
)

reported_failures["estimated_cost"] = (
    reported_failures["estimated_cost"]
    * cost_multiplier
).round(2)

# Approved claims incur repair/replacement cost.
# Rejected claims incur only a small simulated assessment cost.
reported_failures["warranty_cost"] = np.where(
    reported_failures["approved"],
    reported_failures["estimated_cost"],
    250
)

# Final warranty claims
reported_failures["claim_id"] = [
    f"CLM{i:07d}"
    for i in range(1, len(reported_failures) + 1)
]

# Simulated resolution duration
reported_failures["resolution_days"] = rng.integers(
    3,
    31,
    size=len(reported_failures)
)

reported_failures["resolution_date"] = (
    reported_failures["claim_date"]
    + pd.to_timedelta(
        reported_failures["resolution_days"],
        unit="D"
    )
)

claims_df = reported_failures[[
    "claim_id",
    "unit_id",
    "sale_id",
    "product_id",
    "model",
    "family",
    "region",
    "batch_id",
    "shipment_date",
    "installation_date",
    "failure_date",
    "claim_date",
    "failure_mode",
    "claim_status",
    "rejection_reason",
    "resolution_date",
    "resolution_days",
    "warranty_cost"
]].copy()

# Saving to csv
claim_path = Path(RAW_DIR / "warranty_claims.csv")
if not claim_path.exists():
    claims_df.to_csv(
        RAW_DIR / "warranty_claims.csv",
        index=False
    )
    print("File is successfully saved!")

else:
    print("File already exists!")
    user_input = input("Do want to overwrite the existing file (Press any key/'q' for quit): ")
    if not user_input == "q" or user_input == "Q":
        claims_df.to_csv(
        RAW_DIR / "warranty_claims.csv",
        index=False
    )
        print("File is successfully saved!")
    else:
        print("Program executed!")

# Validations
print("Units sold:", len(units))
print("Failure events:", len(failure_events))
print("Claims reported:", len(claims_df))

print("\nClaims by status:")
print(claims_df["claim_status"].value_counts())

print("\nClaims by failure mode:")
print(claims_df["failure_mode"].value_counts())

print("\nTotal warranty cost:")
print(claims_df["warranty_cost"].sum())

print("\nProblem batch:", problem_batch)

print("\nDuplicate claim IDs:",
      claims_df["claim_id"].duplicated().sum())

print("Duplicate unit IDs in claims:",
      claims_df["unit_id"].duplicated().sum())

print("\nFiles exported successfully.")