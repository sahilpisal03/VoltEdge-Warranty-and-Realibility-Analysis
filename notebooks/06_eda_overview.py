# Importing essential libraries
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Setting the directories
BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"

# Reading the files 
products = pd.read_csv(RAW_DIR / "product_master.csv")
sales = pd.read_csv(RAW_DIR / "sales_transactions.csv")
units = pd.read_csv(RAW_DIR / "unit_registry.csv")
failures = pd.read_csv(RAW_DIR / "failure_events.csv")
claims = pd.read_csv(RAW_DIR / "warranty_claims.csv")

# Fomatting dates across all datasets
date_columns = {
    "sales": ["shipment_date"],
    "units": ["shipment_date", "installation_date"],
    "failures": [
        "shipment_date",
        "installation_date",
        "warranty_end_date",
        "failure_date"
    ],
    "claims": [
        "shipment_date",
        "installation_date",
        "failure_date",
        "claim_date",
        "resolution_date"
    ]
}

for column in date_columns["sales"]:
    sales[column] = pd.to_datetime(sales[column])

for column in date_columns["units"]:
    units[column] = pd.to_datetime(units[column])

for column in date_columns["failures"]:
    failures[column] = pd.to_datetime(failures[column])

for column in date_columns["claims"]:
    claims[column] = pd.to_datetime(claims[column])

# Dataset overview
datasets = {
    "product_master": products,
    "sales_transactions": sales,
    "unit_registry": units,
    "failure_events": failures,
    "warranty_claims": claims
}

print("\n================== DATASET OVERVIEW =====================")

for name, df in datasets.items():

    print("=" * 50)
    print(f"Dataset: {name}")
    print("=" * 50)

    print(f"Rows: {df.shape[0]:,}")
    print(f"Columns: {df.shape[1]:,}")

    print("\nColumn names:")
    print(df.columns.tolist())

    print("\nData types and non-null counts:")
    df.info()

# Numerical overview
print("\n================== NUMERICAL OVERVIEW =====================")

for name, df in datasets.items():

    numeric_columns = df.select_dtypes(
        include="number"
    ).columns

    if len(numeric_columns) > 0:

        print(f"\nDataset: {name}")

        print(
            df[numeric_columns]
            .describe()
            .round(2)
        )

# Date range Overview 
print("\n================== DATE RANGE OVERVIEW =====================")

for name, df in datasets.items():

    date_columns = df.select_dtypes(
        include="datetime"
    ).columns

    print(f"\n{name.title()}: ")

    for column in date_columns:
        print(
            f"{column}: "
            f"{df[column].min().date()} -> "
            f"{df[column].max().date()}"
        )

# EDA Visualizations
PLOT_DIR = Path(BASE_DIR / "notebooks" / "outputs" / "plots")

categorical_columns = {
    "product_master": ["product_id"],
    "sales_transactions": ["region", "product_id"],
    "unit_registry": ["product_id"],
    "failure_events": ["product_id", "failure_mode", "region"],
    "warranty_claims": ["claim_status", "product_id"]
}

for dataset_name, columns in categorical_columns.items():

    df = datasets[dataset_name]

    for column in columns:

        if column not in df.columns:
            continue

        counts = df[column].value_counts()

        plt.figure(figsize=(10, 5))

        counts.plot(kind="bar")

        plt.title(f"{dataset_name}: Distribution of {column}")
        plt.xlabel(column)
        plt.ylabel("Count")
        plt.xticks(rotation=45, ha="right")
        plt.tight_layout()

        file_name = f"{dataset_name}_{column}_distribution.png"

        plt.savefig(
            PLOT_DIR / file_name,
            dpi=300,
            bbox_inches="tight"
        )

        plt.show()
        plt.close()

# Numerical distributions

for dataset_name, df in datasets.items():

    numeric_columns = df.select_dtypes(
        include="number"
    ).columns

    # Exclude identifier columns from numerical analysis
    numeric_columns = [
        column for column in numeric_columns
        if not column.endswith("_id")
    ]

    for column in numeric_columns:

        plt.figure(figsize=(8, 5))

        plt.hist(
            df[column].dropna(),
            bins=30,
            edgecolor="black"
        )

        plt.title(f"{dataset_name}: Distribution of {column}")
        plt.xlabel(column)
        plt.ylabel("Frequency")
        plt.tight_layout()

        file_name = f"{dataset_name}_{column}_histogram.png"

        plt.savefig(
            PLOT_DIR / file_name,
            dpi=300,
            bbox_inches="tight"
        )

        plt.show()
        plt.close()

print(f"\nCharts saved to: {PLOT_DIR}")

# Monthly sales trend

monthly_sales = (
    sales.groupby(sales["shipment_date"].dt.to_period("M"))["quantity_sold"].sum()
)

monthly_sales.index = monthly_sales.index.to_timestamp()

plt.figure(figsize=(14, 6))

plt.plot(
    monthly_sales.index,
    monthly_sales.values,
    marker="o"
)

plt.title("Monthly Sales Volume Trend")
plt.xlabel("Month")
plt.ylabel("Units sold")

plt.xticks(rotation=45)
plt.grid(True, alpha=0.3)
plt.tight_layout()

plt.savefig(
    PLOT_DIR / "monthly_sales_trend.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# Monthly failure cases

monthly_failures = (
    failures.groupby(failures["failure_date"].dt.to_period("M"))["unit_id"].nunique()
)

monthly_failures.index = monthly_failures.index.to_timestamp()

plt.figure(figsize=(14, 6))

plt.plot(
    monthly_failures.index,
    monthly_failures.values,
    marker="o"
)

plt.title("Monthly Failure Events Trend")
plt.xlabel("Month")
plt.ylabel("Number of failure events")

plt.xticks(rotation=45)
plt.grid(True, alpha=0.3)
plt.tight_layout()

plt.savefig(
    PLOT_DIR / "monthly_failure_events_trend.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# Monthly Claims Trend

monthly_claims = (
    claims.groupby(claims["claim_date"].dt.to_period("M"))["claim_id"].nunique()
)

monthly_claims.index = monthly_claims.index.to_timestamp()

plt.figure(figsize=(14, 6))

plt.plot(
    monthly_claims.index,
    monthly_claims.values,
    marker="o"
)

plt.title("Monthly Claim Trend")
plt.xlabel("Month")
plt.ylabel("Number of Claims")
plt.xticks(rotation=45)
plt.grid(True, alpha=0.3)
plt.tight_layout()

plt.savefig(
    PLOT_DIR / "monthly_claims_trend",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# Monthly Claim Resolution Trend
monthly_claims_resolved = (
    claims.groupby(claims["resolution_date"].dt.to_period("M"))["claim_id"].nunique()
)

monthly_claims_approved = (
    claims[claims["claim_status"] == "Approved"]
    .groupby(claims["resolution_date"].dt.to_period("M"))["claim_id"]
    .nunique()
    .reindex(monthly_claims_resolved.index, fill_value=0)
)

monthly_claims_rejected = (
    claims[claims["claim_status"] == "Rejected"]
    .groupby(claims["resolution_date"].dt.to_period("M"))["claim_id"]
    .nunique()
    .reindex(monthly_claims_resolved.index, fill_value=0)
)

# Convert PeriodIndex to timestamps for clean Matplotlib plotting
x = monthly_claims_resolved.index.to_timestamp()

plt.figure(figsize=(14, 6))
plt.plot(x, monthly_claims_resolved.values, marker="o", label="Resolved", color="steelblue")
plt.plot(x, monthly_claims_approved.values, marker="o", label="Approved", color="red")
plt.plot(x, monthly_claims_rejected.values, marker="o", label="Rejected", color="green")

plt.title("Monthly Claim Resolution Trend")
plt.xlabel("Month")
plt.ylabel("Number of Claims Resolved")
plt.xticks(rotation=45)
plt.grid(True, alpha=0.3)
plt.tight_layout()

plt.savefig(
    PLOT_DIR / "monthly_claims_resolved_trend",
    dpi=300,
    bbox_inches="tight"
)

plt.show()