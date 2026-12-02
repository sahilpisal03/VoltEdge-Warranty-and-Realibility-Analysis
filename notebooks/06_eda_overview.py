# Importing essential libraries
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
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

    datetime_columns = df.select_dtypes(
        include=["datetime"]
    ).columns

    print(f"\n{name.title()}:")

    for column in datetime_columns:
        print(
            f"{column}: "
            f"{df[column].min().date()} -> "
            f"{df[column].max().date()}"
        )

# EDA Visualizations
PLOT_DIR = BASE_DIR / "notebooks" / "outputs" / "plots"
PLOT_DIR.mkdir(parents=True, exist_ok=True)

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
plt.ylabel("Number of unique failed units")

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

# Monthly Claims resolved vs Overall Claims
plt.figure(figsize=(14, 6))

plt.plot(
    monthly_claims.index, monthly_claims.values, marker="o", color="steelblue", label="overall"
)
plt.plot(
    x, monthly_claims_resolved.values, marker="o", color="red", label="resolved"
)

plt.title("Monthly Claims vs Resolved Claims")
plt.xlabel("Month")
plt.ylabel("Number of Claims/Number of Claims Resolved")
plt.xticks(rotation=45)
plt.grid(True, alpha=0.3)
plt.tight_layout()

plt.savefig(
    PLOT_DIR / "monthly_claims_vs_claims_resolved.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# Failure rate by Products 

failed_products = (
    failures.groupby("product_id")["unit_id"]
    .nunique()
)

sold_products = (
    units.groupby("product_id")["unit_id"]
    .nunique()
)

product_df = pd.concat(
    [
        failed_products.rename("failed_units"),
        sold_products.rename("units_sold")
    ],
    axis=1
).fillna(0)

product_df["failure_rate"] = (
    product_df["failed_units"] /
    product_df["units_sold"].replace(0, np.nan)
)

product_df["failure_rate_pct"] = product_df["failure_rate"] * 100

product_df = product_df.sort_values(
    "failure_rate_pct",
    ascending=False
)

print(product_df.round(3))

# Failure Rate by Failure modes

failed_modes = (
    failures.groupby("failure_mode")["unit_id"]
    .nunique()
)

total_units = units["unit_id"].nunique()

failure_mode_df = pd.DataFrame({
    "failed_units": failed_modes,
    "total_units": total_units
})

failure_mode_df["failure_rate_pct"] = (
    failure_mode_df["failed_units"] /
    failure_mode_df["total_units"] * 100
)

failure_mode_df = failure_mode_df.sort_values(
    "failure_rate_pct",
    ascending=False
)

print(failure_mode_df.round(3))

# Parento Analysis of Failure Modes

mode_counts = (
    failures["failure_mode"]
    .dropna()
    .value_counts()
    .sort_values(ascending=False)
)

pareto_df = pd.DataFrame({
    "failure_count": mode_counts,
    "pct_of_total": (mode_counts / mode_counts.sum()) * 100,
    "cumulative_pct": (mode_counts.cumsum() / mode_counts.sum()) * 100,
})

pareto_df.index.name = "failure_mode"

print(pareto_df.round(2))

top_2_pct = pareto_df["cumulative_pct"].iloc[1] if len(pareto_df) >= 2 else 100.0
top_3_pct = pareto_df["cumulative_pct"].iloc[2] if len(pareto_df) >= 3 else 100.0
print(f"Top 2 cumulative share: {top_2_pct:.2f}%")
print(f"Top 3 cumulative share: {top_3_pct:.2f}%")

PLOT_DIR.mkdir(parents=True, exist_ok=True)
x = range(len(pareto_df))

fig, ax1 = plt.subplots(figsize=(14, 6))

bars = ax1.bar(
    x,
    pareto_df["failure_count"],
    color="steelblue",
    label="Failure Count",
)
ax1.set_xlabel("Failure Mode")
ax1.set_ylabel("Failure Count", color="steelblue")
ax1.tick_params(axis="y", labelcolor="steelblue")
ax1.set_xticks(x)
ax1.set_xticklabels(pareto_df.index.astype(str), rotation=45, ha="right")

ax2 = ax1.twinx()
line = ax2.plot(
    x,
    pareto_df["cumulative_pct"],
    color="#d95f02",
    marker="o",
    linewidth=2,
    label="Cumulative %",
)
ax2.set_ylabel("Cumulative Percentage (%)", color="#d95f02")
ax2.tick_params(axis="y", labelcolor="#d95f02")
ax2.set_ylim(0, 105)

ax2.axhline(80, color="gray", linestyle="--", linewidth=1, alpha=0.7)

plt.title("Pareto Analysis of Failure Modes")
fig.tight_layout()
plt.savefig(PLOT_DIR / "pareto_analysis_failure_modes.png", dpi=300, bbox_inches="tight")
plt.show()

# Top 10 Failed Batches

batch_failures = (
    failures.groupby("batch_id")["product_id"]
    .count()
    .sort_values(ascending=False)
).head(10)

plt.figure(figsize=(10, 6))

plt.bar(
    batch_failures.index.astype(str),
    batch_failures.values,
    color="steelblue"
)

plt.title("Failure count by Batch")
plt.xlabel("Batch")
plt.ylabel("Failure Count")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()

plt.savefig(
    PLOT_DIR / "failure_count_batch.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# Top 10 Failed Batches by Failure Rate

# Batch failure rate

batch_failed_units = (
    failures.groupby("batch_id")["unit_id"]
    .nunique()
)

batch_total_units = (
    units.groupby("batch_id")["unit_id"]
    .nunique()
)

batch_df = pd.concat(
    [
        batch_failed_units.rename("failed_units"),
        batch_total_units.rename("total_units")
    ],
    axis=1
).fillna(0)

batch_df["failure_rate_pct"] = (
    batch_df["failed_units"] /
    batch_df["total_units"].replace(0, np.nan)
) * 100

batch_df = batch_df.sort_values(
    "failure_rate_pct",
    ascending=False
)

print(batch_df.head(10).round(3))

# Plot top 10 batches by failure rate
top_batches = batch_df.head(10)

plt.figure(figsize=(12, 5))

plt.bar(
    top_batches.index.astype(str),
    top_batches["failure_rate_pct"],
    color="steelblue"
)

plt.title("Top 10 Batches by Failure Rate")
plt.xlabel("Batch ID")
plt.ylabel("Failure Rate (%)")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()

plt.savefig(
    PLOT_DIR / "failure_rate_batch.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# Failure rate by Regions

region_failed_units = (
    failures.groupby("region")["unit_id"]
    .nunique()
)

region_total_units = (
    units.groupby("region")["unit_id"]
    .nunique()
)

region_df = pd.concat(
    [
        region_failed_units.rename("failed_units"),
        region_total_units.rename("total_units")
    ],
    axis=1
).fillna(0)

region_df["failure_rate_pct"] = (
    region_df["failed_units"] /
    region_df["total_units"].replace(0, np.nan)
) * 100

region_df = region_df.sort_values(
    "failure_rate_pct",
    ascending=False
)

print(region_df.round(3))

plt.figure(figsize=(10, 5))

plt.bar(
    region_df.index.astype(str),
    region_df["failure_rate_pct"],
    color="steelblue"
)

plt.title("Failure Rate by Region")
plt.xlabel("Region")
plt.ylabel("Failure Rate (%)")
plt.tight_layout()

plt.savefig(
    PLOT_DIR / "failure_rate_region.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# Claims vs Failures Comparison

failure_counts = failures.groupby("product_id")["product_id"].count()
claim_counts = claims.groupby("product_id")["claim_id"].count()

comp_df = (
    pd.DataFrame({
        "failures": failure_counts,
        "claims": claim_counts
    })
    .fillna(0)
    .sort_values("failures", ascending=False)
)

x = np.arange(len(comp_df))
width = 0.26

PLOT_DIR.mkdir(parents=True, exist_ok=True)
fig, ax = plt.subplots(figsize=(14, 6))

ax.bar(x - width, comp_df["failures"], width=width, color="steelblue", label="Failures")
ax.bar(x, comp_df["claims"], width=width, color="#e07a5f", label="Claims")

ax.set_title("Claims vs. Failures by Product")
ax.set_xlabel("Product ID")
ax.set_ylabel("Count")
ax.set_xticks(x)
ax.set_xticklabels(comp_df.index.astype(str), rotation=45, ha="right")
ax.legend()
ax.grid(axis="y", alpha=0.3)

fig.tight_layout()
plt.savefig(PLOT_DIR / "claims_vs_failures.png", dpi=300, bbox_inches="tight")
plt.show()

# Failure mode by product 

# 1. Build 2D matrix: rows = failure_mode, columns = product_id
matrix = pd.crosstab(failures["failure_mode"], failures["product_id"])

# Optional: order rows & columns by total failures (highest first)
matrix = matrix.loc[
    matrix.sum(axis=1).sort_values(ascending=False).index,
    matrix.sum(axis=0).sort_values(ascending=False).index,
]

# Optional: keep top N products if there are many
# matrix = matrix.iloc[:, :15]

PLOT_DIR.mkdir(parents=True, exist_ok=True)
fig, ax = plt.subplots(figsize=(14, 7))

im = ax.imshow(matrix.values, cmap="YlOrRd", aspect="auto")

# 2. Set ticks and labels
ax.set_xticks(np.arange(matrix.shape[1]))
ax.set_yticks(np.arange(matrix.shape[0]))
ax.set_xticklabels(matrix.columns.astype(str), rotation=45, ha="right")
ax.set_yticklabels(matrix.index.astype(str))

ax.set_xlabel("Product ID")
ax.set_ylabel("Failure Mode")
ax.set_title("Failure Count Heatmap: Failure Mode vs. Product")

# 3. Add exact counts inside each cell
threshold = matrix.values.max() / 2 if matrix.values.size else 0
for i in range(matrix.shape[0]):
    for j in range(matrix.shape[1]):
        val = int(matrix.values[i, j])
        text_color = "white" if val > threshold else "black"
        ax.text(j, i, str(val), ha="center", va="center", color=text_color, fontsize=9)

# 4. Add colorbar legend
cbar = fig.colorbar(im, ax=ax)
cbar.set_label("Failure Count")

fig.tight_layout()
plt.savefig(PLOT_DIR / "heatmap_failure_mode_product.png", dpi=300, bbox_inches="tight")
plt.show()

# Claim Cost vs Failure Mode Comparison

failure_counts = failures.groupby("failure_mode")["product_id"].count()
claim_cost = claims.groupby("failure_mode")["warranty_cost"].sum()

comp_df = (
    pd.DataFrame({
        "failures": failure_counts,
        "claim_cost": claim_cost,
    })
    .fillna(0)
    .sort_values("failures", ascending=False)
)

x = np.arange(len(comp_df))

PLOT_DIR.mkdir(parents=True, exist_ok=True)
fig, ax1 = plt.subplots(figsize=(14, 6))

# Left axis: Failure count bars
ax1.bar(x, comp_df["failures"], width=0.5, color="steelblue", label="Failure Count")
ax1.set_xlabel("Failure Mode")
ax1.set_ylabel("Failure Count", color="steelblue")
ax1.tick_params(axis="y", labelcolor="steelblue")
ax1.set_xticks(x)
ax1.set_xticklabels(comp_df.index.astype(str), rotation=45, ha="right")
ax1.grid(axis="y", alpha=0.3)

# Right axis: Total warranty / claim cost line
ax2 = ax1.twinx()
ax2.plot(
    x,
    comp_df["claim_cost"],
    color="#e07a5f",
    marker="o",
    linewidth=2,
    label="Claim / Warranty Cost",
)
ax2.set_ylabel("Claim / Warranty Cost", color="#e07a5f")
ax2.tick_params(axis="y", labelcolor="#e07a5f")

# Combine legends from both axes
handles1, labels1 = ax1.get_legend_handles_labels()
handles2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(handles1 + handles2, labels1 + labels2, loc="upper right")

plt.title("Claim / Warranty Cost vs. Failure Count by Failure Mode")
fig.tight_layout()
plt.savefig(PLOT_DIR / "claims_cost_vs_failures_mode.png", dpi=300, bbox_inches="tight")
plt.show()# VoltEdge — Exploratory Data Analysis
# Libraries
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

# ---------------------------------------------------------------------
# 1. Paths and data loading
# ---------------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"
PLOT_DIR = BASE_DIR / "notebooks" / "outputs" / "plots"
PLOT_DIR.mkdir(parents=True, exist_ok=True)

products = pd.read_csv(RAW_DIR / "product_master.csv")
sales = pd.read_csv(RAW_DIR / "sales_transactions.csv")
units = pd.read_csv(RAW_DIR / "unit_registry.csv")
failures = pd.read_csv(RAW_DIR / "failure_events.csv")
claims = pd.read_csv(RAW_DIR / "warranty_claims.csv")

datasets = {
    "product_master": products,
    "sales_transactions": sales,
    "unit_registry": units,
    "failure_events": failures,
    "warranty_claims": claims,
}

# ---------------------------------------------------------------------
# 2. Date formatting
# ---------------------------------------------------------------------

date_columns = {
    "sales_transactions": ["shipment_date"],
    "unit_registry": ["shipment_date", "installation_date"],
    "failure_events": [
        "shipment_date",
        "installation_date",
        "warranty_end_date",
        "failure_date",
    ],
    "warranty_claims": [
        "shipment_date",
        "installation_date",
        "failure_date",
        "claim_date",
        "resolution_date",
    ],
}

for dataset_name, columns in date_columns.items():
    df = datasets[dataset_name]
    for column in columns:
        if column in df.columns:
            df[column] = pd.to_datetime(df[column], errors="coerce")

# ---------------------------------------------------------------------
# 3. Dataset overview
# ---------------------------------------------------------------------

print("\n================ DATASET OVERVIEW ================")

for name, df in datasets.items():
    print("\n" + "=" * 55)
    print(f"Dataset: {name}")
    print("=" * 55)
    print(f"Rows: {df.shape[0]:,}")
    print(f"Columns: {df.shape[1]:,}")
    print("\nColumn names:")
    print(df.columns.tolist())
    print("\nData types and non-null counts:")
    df.info()

# ---------------------------------------------------------------------
# 4. Numerical overview
# ---------------------------------------------------------------------

print("\n================ NUMERICAL OVERVIEW ================")

for name, df in datasets.items():
    numeric_columns = df.select_dtypes(include="number").columns
    if len(numeric_columns) > 0:
        print(f"\nDataset: {name}")
        print(df[numeric_columns].describe().round(2))

# ---------------------------------------------------------------------
# 5. Date range overview
# ---------------------------------------------------------------------

print("\n================ DATE RANGE OVERVIEW ================")

for name, df in datasets.items():
    datetime_columns = df.select_dtypes(include=["datetime"]).columns
    print(f"\n{name}:")
    for column in datetime_columns:
        if df[column].notna().any():
            print(
                f"{column}: "
                f"{df[column].min().date()} -> {df[column].max().date()}"
            )
        else:
            print(f"{column}: no valid dates")

# ---------------------------------------------------------------------
# 6. Categorical distributions
# ---------------------------------------------------------------------

categorical_columns = {
    "product_master": ["product_id"],
    "sales_transactions": ["region", "product_id"],
    "unit_registry": ["product_id"],
    "failure_events": ["product_id", "failure_mode", "region"],
    "warranty_claims": ["claim_status", "product_id"],
}

for dataset_name, columns in categorical_columns.items():
    df = datasets[dataset_name]

    for column in columns:
        if column not in df.columns:
            continue

        counts = df[column].value_counts(dropna=False)

        fig, ax = plt.subplots(figsize=(10, 5))
        counts.plot(kind="bar", ax=ax)
        ax.set_title(f"{dataset_name}: Distribution of {column}")
        ax.set_xlabel(column)
        ax.set_ylabel("Record count")
        ax.tick_params(axis="x", rotation=45)
        fig.tight_layout()
        fig.savefig(
            PLOT_DIR / f"{dataset_name}_{column}_distribution.png",
            dpi=300,
            bbox_inches="tight",
        )
        plt.show()
        plt.close(fig)

# ---------------------------------------------------------------------
# 7. Numerical distributions
# ---------------------------------------------------------------------

for dataset_name, df in datasets.items():
    numeric_columns = df.select_dtypes(include="number").columns
    numeric_columns = [
        column for column in numeric_columns
        if not column.lower().endswith("_id")
    ]

    for column in numeric_columns:
        values = df[column].dropna()
        if values.empty:
            continue

        fig, ax = plt.subplots(figsize=(8, 5))
        ax.hist(values, bins=30, edgecolor="black")
        ax.set_title(f"{dataset_name}: Distribution of {column}")
        ax.set_xlabel(column)
        ax.set_ylabel("Frequency")
        fig.tight_layout()
        fig.savefig(
            PLOT_DIR / f"{dataset_name}_{column}_histogram.png",
            dpi=300,
            bbox_inches="tight",
        )
        plt.show()
        plt.close(fig)

print(f"\nCharts saved to: {PLOT_DIR}")

# ---------------------------------------------------------------------
# 8. Monthly sales trend
# ---------------------------------------------------------------------

monthly_sales = (
    sales.dropna(subset=["shipment_date"])
    .groupby(sales["shipment_date"].dt.to_period("M"))["quantity_sold"]
    .sum()
)
monthly_sales.index = monthly_sales.index.to_timestamp()

fig, ax = plt.subplots(figsize=(14, 6))
ax.plot(monthly_sales.index, monthly_sales.values, marker="o")
ax.set_title("Monthly Sales Volume Trend")
ax.set_xlabel("Month")
ax.set_ylabel("Units sold")
ax.tick_params(axis="x", rotation=45)
ax.grid(True, alpha=0.3)
fig.tight_layout()
fig.savefig(PLOT_DIR / "monthly_sales_trend.png", dpi=300, bbox_inches="tight")
plt.show()
plt.close(fig)

# ---------------------------------------------------------------------
# 9. Monthly failures
# Note: this counts unique units with a recorded failure in each month,
# not necessarily the total number of repeat failure events.
# ---------------------------------------------------------------------

monthly_failures = (
    failures.dropna(subset=["failure_date"])
    .groupby(failures["failure_date"].dt.to_period("M"))["unit_id"]
    .nunique()
)
monthly_failures.index = monthly_failures.index.to_timestamp()

fig, ax = plt.subplots(figsize=(14, 6))
ax.plot(monthly_failures.index, monthly_failures.values, marker="o")
ax.set_title("Monthly Units with Recorded Failures")
ax.set_xlabel("Month")
ax.set_ylabel("Unique failed units")
ax.tick_params(axis="x", rotation=45)
ax.grid(True, alpha=0.3)
fig.tight_layout()
fig.savefig(
    PLOT_DIR / "monthly_units_with_failures_trend.png",
    dpi=300,
    bbox_inches="tight",
)
plt.show()
plt.close(fig)

# ---------------------------------------------------------------------
# 10. Monthly claims received
# ---------------------------------------------------------------------

monthly_claims = (
    claims.dropna(subset=["claim_date"])
    .groupby(claims["claim_date"].dt.to_period("M"))["claim_id"]
    .nunique()
)
monthly_claims.index = monthly_claims.index.to_timestamp()

fig, ax = plt.subplots(figsize=(14, 6))
ax.plot(monthly_claims.index, monthly_claims.values, marker="o")
ax.set_title("Monthly Warranty Claims Received")
ax.set_xlabel("Month")
ax.set_ylabel("Unique claims received")
ax.tick_params(axis="x", rotation=45)
ax.grid(True, alpha=0.3)
fig.tight_layout()
fig.savefig(PLOT_DIR / "monthly_claims_trend.png", dpi=300, bbox_inches="tight")
plt.show()
plt.close(fig)

# ---------------------------------------------------------------------
# 11. Monthly claims resolved, approved and rejected
# ---------------------------------------------------------------------

resolved_claims = claims.dropna(subset=["resolution_date"]).copy()
resolved_claims["resolution_month"] = (
    resolved_claims["resolution_date"].dt.to_period("M")
)

monthly_claims_resolved = (
    resolved_claims.groupby("resolution_month")["claim_id"].nunique()
)
monthly_claims_approved = (
    resolved_claims[resolved_claims["claim_status"].eq("Approved")]
    .groupby("resolution_month")["claim_id"]
    .nunique()
)
monthly_claims_rejected = (
    resolved_claims[resolved_claims["claim_status"].eq("Rejected")]
    .groupby("resolution_month")["claim_id"]
    .nunique()
)

resolution_months = monthly_claims_resolved.index
monthly_claims_approved = monthly_claims_approved.reindex(
    resolution_months, fill_value=0
)
monthly_claims_rejected = monthly_claims_rejected.reindex(
    resolution_months, fill_value=0
)
resolution_dates = resolution_months.to_timestamp()

fig, ax = plt.subplots(figsize=(14, 6))
ax.plot(
    resolution_dates, monthly_claims_resolved.values,
    marker="o", label="Resolved", color="steelblue"
)
ax.plot(
    resolution_dates, monthly_claims_approved.values,
    marker="o", label="Approved", color="red"
)
ax.plot(
    resolution_dates, monthly_claims_rejected.values,
    marker="o", label="Rejected", color="green"
)
ax.set_title("Monthly Claim Resolution Trend")
ax.set_xlabel("Resolution month")
ax.set_ylabel("Unique claims resolved")
ax.tick_params(axis="x", rotation=45)
ax.grid(True, alpha=0.3)
ax.legend()
fig.tight_layout()
fig.savefig(
    PLOT_DIR / "monthly_claims_resolved_trend.png",
    dpi=300,
    bbox_inches="tight",
)
plt.show()
plt.close(fig)

# ---------------------------------------------------------------------
# 12. Claims received vs claims resolved
# These are monthly inflow/outflow counts, not a backlog calculation.
# Outer alignment preserves missing months as NaN rather than assuming
# they represent zero activity.
# ---------------------------------------------------------------------

monthly_claim_comparison = pd.concat(
    [
        monthly_claims.rename("claims_received"),
        monthly_claims_resolved.rename("claims_resolved"),
    ],
    axis=1,
).sort_index()

comparison_dates = monthly_claim_comparison.index.to_timestamp()

fig, ax = plt.subplots(figsize=(14, 6))
ax.plot(
    comparison_dates,
    monthly_claim_comparison["claims_received"],
    marker="o",
    color="steelblue",
    label="Claims received",
)
ax.plot(
    comparison_dates,
    monthly_claim_comparison["claims_resolved"],
    marker="o",
    color="red",
    label="Claims resolved",
)
ax.set_title("Monthly Claims Received vs Resolved")
ax.set_xlabel("Month")
ax.set_ylabel("Number of unique claims")
ax.tick_params(axis="x", rotation=45)
ax.grid(True, alpha=0.3)
ax.legend()
fig.tight_layout()
fig.savefig(
    PLOT_DIR / "monthly_claims_vs_claims_resolved.png",
    dpi=300,
    bbox_inches="tight",
)
plt.show()
plt.close(fig)

# ---------------------------------------------------------------------
# 13. Reusable function: cumulative failed-unit proportion
# This is a crude cumulative proportion, not exposure-adjusted reliability.
# ---------------------------------------------------------------------

def calculate_unit_failure_rate(
    population_df,
    failed_df,
    group_column,
    population_name="total_units",
):
    """Calculate unique failed units / unique registered units per group."""

    required_population = {group_column, "unit_id"}
    required_failures = {group_column, "unit_id"}

    missing_population = required_population - set(population_df.columns)
    missing_failures = required_failures - set(failed_df.columns)

    if missing_population:
        raise KeyError(
            f"Population dataset is missing columns: {missing_population}"
        )
    if missing_failures:
        raise KeyError(
            f"Failure dataset is missing columns: {missing_failures}"
        )

    population = (
        population_df.dropna(subset=[group_column, "unit_id"])
        .groupby(group_column)["unit_id"]
        .nunique()
        .rename(population_name)
    )

    failed = (
        failed_df.dropna(subset=[group_column, "unit_id"])
        .groupby(group_column)["unit_id"]
        .nunique()
        .rename("failed_units")
    )

    result = pd.concat([failed, population], axis=1)
    result["failed_units"] = result["failed_units"].fillna(0)

    result["failure_rate_pct"] = (
        result["failed_units"]
        .div(result[population_name].replace(0, np.nan))
        * 100
    )

    return result.sort_values("failure_rate_pct", ascending=False)


# ---------------------------------------------------------------------
# 14. Failure rate by product
# ---------------------------------------------------------------------

product_df = calculate_unit_failure_rate(
    population_df=units,
    failed_df=failures,
    group_column="product_id",
    population_name="registered_units",
)

print("\n================ FAILURE RATE BY PRODUCT ================")
print(product_df.round(3))

# ---------------------------------------------------------------------
# 15. Failure-mode frequency and population incidence
# A unit can have more than one failure mode, so mode percentages
# should not be added together to calculate overall failure percentage.
# ---------------------------------------------------------------------

failed_modes = (
    failures.dropna(subset=["failure_mode", "unit_id"])
    .groupby("failure_mode")["unit_id"]
    .nunique()
    .sort_values(ascending=False)
)

total_registered_units = units["unit_id"].nunique()

failure_mode_df = pd.DataFrame({
    "unique_failed_units": failed_modes,
})
failure_mode_df["total_registered_units"] = total_registered_units
failure_mode_df["population_incidence_pct"] = (
    failure_mode_df["unique_failed_units"]
    / total_registered_units
    * 100
)

print("\n================ FAILURE MODE ANALYSIS ================")
print(failure_mode_df.round(3))

# ---------------------------------------------------------------------
# 16. Pareto analysis of failure modes
# This chart uses failure records (rows), not unique failed units.
# ---------------------------------------------------------------------

mode_counts = (
    failures["failure_mode"]
    .dropna()
    .value_counts()
    .sort_values(ascending=False)
)

pareto_df = pd.DataFrame({"failure_count": mode_counts})
pareto_df["pct_of_total"] = (
    pareto_df["failure_count"] / pareto_df["failure_count"].sum() * 100
)
pareto_df["cumulative_pct"] = pareto_df["pct_of_total"].cumsum()
pareto_df.index.name = "failure_mode"

print("\n================ FAILURE MODE PARETO ================")
print(pareto_df.round(2))

if len(pareto_df) >= 2:
    top_2_pct = pareto_df["cumulative_pct"].iloc[1]
else:
    top_2_pct = pareto_df["cumulative_pct"].iloc[-1] if len(pareto_df) else 0

if len(pareto_df) >= 3:
    top_3_pct = pareto_df["cumulative_pct"].iloc[2]
else:
    top_3_pct = pareto_df["cumulative_pct"].iloc[-1] if len(pareto_df) else 0

print(f"Top 2 cumulative share: {top_2_pct:.2f}%")
print(f"Top 3 cumulative share: {top_3_pct:.2f}%")

if not pareto_df.empty:
    x_positions = np.arange(len(pareto_df))
    fig, ax1 = plt.subplots(figsize=(14, 6))

    ax1.bar(
        x_positions,
        pareto_df["failure_count"],
        color="steelblue",
        label="Failure records",
    )
    ax1.set_xlabel("Failure mode")
    ax1.set_ylabel("Failure record count")
    ax1.set_xticks(x_positions)
    ax1.set_xticklabels(pareto_df.index.astype(str), rotation=45, ha="right")

    ax2 = ax1.twinx()
    ax2.plot(
        x_positions,
        pareto_df["cumulative_pct"],
        color="#d95f02",
        marker="o",
        linewidth=2,
        label="Cumulative %",
    )
    ax2.set_ylabel("Cumulative percentage")
    ax2.set_ylim(0, 105)
    ax2.axhline(80, color="gray", linestyle="--", linewidth=1, alpha=0.7)

    handles1, labels1 = ax1.get_legend_handles_labels()
    handles2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(handles1 + handles2, labels1 + labels2, loc="upper right")

    plt.title("Pareto Analysis of Failure Modes")
    fig.tight_layout()
    fig.savefig(
        PLOT_DIR / "pareto_analysis_failure_modes.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.show()
    plt.close(fig)

# ---------------------------------------------------------------------
# 17. Batch failure count
# ---------------------------------------------------------------------

batch_failure_counts = (
    failures.dropna(subset=["batch_id"])
    .groupby("batch_id")
    .size()
    .sort_values(ascending=False)
    .head(10)
)

fig, ax = plt.subplots(figsize=(10, 6))
ax.bar(
    batch_failure_counts.index.astype(str),
    batch_failure_counts.values,
    color="steelblue",
)
ax.set_title("Top 10 Batches by Failure Record Count")
ax.set_xlabel("Batch ID")
ax.set_ylabel("Failure records")
ax.tick_params(axis="x", rotation=45)
fig.tight_layout()
fig.savefig(
    PLOT_DIR / "failure_count_batch.png",
    dpi=300,
    bbox_inches="tight",
)
plt.show()
plt.close(fig)

# ---------------------------------------------------------------------
# 18. Batch failure rate
# ---------------------------------------------------------------------

batch_df = calculate_unit_failure_rate(
    population_df=units,
    failed_df=failures,
    group_column="batch_id",
    population_name="registered_units",
)

print("\n================ FAILURE RATE BY BATCH ================")
print(batch_df.head(10).round(3))

top_batches = batch_df.head(10)

fig, ax = plt.subplots(figsize=(12, 5))
ax.bar(
    top_batches.index.astype(str),
    top_batches["failure_rate_pct"],
    color="steelblue",
)
ax.set_title("Top 10 Batches by Cumulative Failure Proportion")
ax.set_xlabel("Batch ID")
ax.set_ylabel("Units with recorded failure (%)")
ax.tick_params(axis="x", rotation=45)
fig.tight_layout()
fig.savefig(
    PLOT_DIR / "failure_rate_batch.png",
    dpi=300,
    bbox_inches="tight",
)
plt.show()
plt.close(fig)

# ---------------------------------------------------------------------
# 19. Regional failure rate
# ---------------------------------------------------------------------

region_df = calculate_unit_failure_rate(
    population_df=units,
    failed_df=failures,
    group_column="region",
    population_name="registered_units",
)

print("\n================ FAILURE RATE BY REGION ================")
print(region_df.round(3))

fig, ax = plt.subplots(figsize=(10, 5))
ax.bar(
    region_df.index.astype(str),
    region_df["failure_rate_pct"],
    color="steelblue",
)
ax.set_title("Cumulative Failure Proportion by Region")
ax.set_xlabel("Region")
ax.set_ylabel("Units with recorded failure (%)")
fig.tight_layout()
fig.savefig(
    PLOT_DIR / "failure_rate_region.png",
    dpi=300,
    bbox_inches="tight",
)
plt.show()
plt.close(fig)

# ---------------------------------------------------------------------
# 20. Claims vs failures by product
# Failures are counted as failure records; claims are unique claim IDs.
# These are different business measures and should be labelled clearly.
# ---------------------------------------------------------------------

failure_records_by_product = (
    failures.groupby("product_id").size().rename("failure_records")
)
claims_by_product = (
    claims.groupby("product_id")["claim_id"]
    .nunique()
    .rename("unique_claims")
)

product_claim_failure_df = pd.concat(
    [failure_records_by_product, claims_by_product],
    axis=1,
).fillna(0)

print("\n================ CLAIMS VS FAILURES BY PRODUCT ================")
print(product_claim_failure_df)

x_positions = np.arange(len(product_claim_failure_df))
width = 0.36

fig, ax = plt.subplots(figsize=(14, 6))
ax.bar(
    x_positions - width / 2,
    product_claim_failure_df["failure_records"],
    width=width,
    color="steelblue",
    label="Failure records",
)
ax.bar(
    x_positions + width / 2,
    product_claim_failure_df["unique_claims"],
    width=width,
    color="#e07a5f",
    label="Unique claims",
)
ax.set_title("Failure Records vs Warranty Claims by Product")
ax.set_xlabel("Product ID")
ax.set_ylabel("Count")
ax.set_xticks(x_positions)
ax.set_xticklabels(
    product_claim_failure_df.index.astype(str),
    rotation=45,
    ha="right",
)
ax.legend()
ax.grid(axis="y", alpha=0.3)
fig.tight_layout()
fig.savefig(
    PLOT_DIR / "claims_vs_failures.png",
    dpi=300,
    bbox_inches="tight",
)
plt.show()
plt.close(fig)

# ---------------------------------------------------------------------
# 21. Failure mode by product heatmap
# Uses failure-record counts.
# ---------------------------------------------------------------------

matrix = pd.crosstab(
    failures["failure_mode"],
    failures["product_id"],
)

matrix = matrix.loc[
    matrix.sum(axis=1).sort_values(ascending=False).index,
    matrix.sum(axis=0).sort_values(ascending=False).index,
]

fig, ax = plt.subplots(figsize=(14, 7))
im = ax.imshow(matrix.values, cmap="YlOrRd", aspect="auto")

ax.set_xticks(np.arange(matrix.shape[1]))
ax.set_yticks(np.arange(matrix.shape[0]))
ax.set_xticklabels(matrix.columns.astype(str), rotation=45, ha="right")
ax.set_yticklabels(matrix.index.astype(str))
ax.set_xlabel("Product ID")
ax.set_ylabel("Failure mode")
ax.set_title("Failure Record Count: Failure Mode vs Product")

threshold = matrix.values.max() / 2 if matrix.values.size else 0

for i in range(matrix.shape[0]):
    for j in range(matrix.shape[1]):
        value = int(matrix.values[i, j])
        text_color = "white" if value > threshold else "black"
        ax.text(
            j, i, str(value),
            ha="center",
            va="center",
            color=text_color,
            fontsize=9,
        )

colorbar = fig.colorbar(im, ax=ax)
colorbar.set_label("Failure record count")

fig.tight_layout()
fig.savefig(
    PLOT_DIR / "heatmap_failure_mode_product.png",
    dpi=300,
    bbox_inches="tight",
)
plt.show()
plt.close(fig)

# ---------------------------------------------------------------------
# 22. Claim cost vs failure mode
# Assumes failure_mode has the same meaning/coding in both datasets.
# ---------------------------------------------------------------------

failure_records_by_mode = (
    failures.groupby("failure_mode")
    .size()
    .rename("failure_records")
)

warranty_cost_by_mode = (
    claims.groupby("failure_mode")["warranty_cost"]
    .sum(min_count=1)
    .rename("total_warranty_cost")
)

cost_failure_df = pd.concat(
    [failure_records_by_mode, warranty_cost_by_mode],
    axis=1,
).fillna(0)

print("\n================ COST VS FAILURE MODE ================")
print(cost_failure_df.sort_values("failure_records", ascending=False))

x_positions = np.arange(len(cost_failure_df))
fig, ax1 = plt.subplots(figsize=(14, 6))

ax1.bar(
    x_positions,
    cost_failure_df["failure_records"],
    width=0.5,
    color="steelblue",
    label="Failure records",
)
ax1.set_xlabel("Failure mode")
ax1.set_ylabel("Failure record count")
ax1.set_xticks(x_positions)
ax1.set_xticklabels(
    cost_failure_df.index.astype(str),
    rotation=45,
    ha="right",
)
ax1.grid(axis="y", alpha=0.3)

ax2 = ax1.twinx()
ax2.plot(
    x_positions,
    cost_failure_df["total_warranty_cost"],
    color="#e07a5f",
    marker="o",
    linewidth=2,
    label="Total warranty cost",
)
ax2.set_ylabel("Total warranty cost")

handles1, labels1 = ax1.get_legend_handles_labels()
handles2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(handles1 + handles2, labels1 + labels2, loc="upper right")

plt.title("Warranty Cost vs Failure Record Count by Failure Mode")
fig.tight_layout()
fig.savefig(
    PLOT_DIR / "claims_cost_vs_failures_mode.png",
    dpi=300,
    bbox_inches="tight",
)
plt.show()
plt.close(fig)

print(f"\nEDA completed. Charts saved to: {PLOT_DIR}")
