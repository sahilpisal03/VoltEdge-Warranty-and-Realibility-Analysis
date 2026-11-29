import pandas as pd
from pathlib import Path

# -----------------------------------
# 1. Load datasets
# -----------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"

products = pd.read_csv(RAW_DIR / "product_master.csv")
sales = pd.read_csv(RAW_DIR / "sales_transactions.csv")
units = pd.read_csv(RAW_DIR / "unit_registry.csv")
failures = pd.read_csv(RAW_DIR / "failure_events.csv")
claims = pd.read_csv(RAW_DIR / "warranty_claims.csv")

# Convert date columns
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
    sales[column] = pd.to_datetime(sales[column], errors="coerce")

for column in date_columns["units"]:
    units[column] = pd.to_datetime(units[column], errors="coerce")

for column in date_columns["failures"]:
    failures[column] = pd.to_datetime(failures[column], errors="coerce")

for column in date_columns["claims"]:
    claims[column] = pd.to_datetime(claims[column], errors="coerce")

# -----------------------------------
# 2. Audit result collector
# -----------------------------------

audit_results = []

def audit_check(check_name, condition, details=""):
    status = "PASS" if condition else "FAIL"

    audit_results.append({
        "check": check_name,
        "status": status,
        "details": details
    })

    print(f"[{status}] {check_name} | {details}")

# -----------------------------------
# 3. Uniqueness checks
# -----------------------------------

audit_check(
    "Unique product IDs",
    products["product_id"].is_unique,
    f"Rows={len(products)}"
)

audit_check(
    "Unique sale IDs",
    sales["sale_id"].is_unique,
    f"Rows={len(sales)}"
)

audit_check(
    "Unique unit IDs",
    units["unit_id"].is_unique,
    f"Rows={len(units)}"
)

audit_check(
    "Unique failure unit IDs",
    failures["unit_id"].is_unique,
    f"Rows={len(failures)}"
)

audit_check(
    "Unique claim IDs",
    claims["claim_id"].is_unique,
    f"Rows={len(claims)}"
)

audit_check(
    "Unique unit IDs in claims",
    claims["unit_id"].is_unique,
    f"Rows={len(claims)}"
)

# -----------------------------------
# 4. Referential integrity
# -----------------------------------

audit_check(
    "Sales product IDs exist in product master",
    sales["product_id"].isin(products["product_id"]).all()
)

audit_check(
    "Unit product IDs exist in product master",
    units["product_id"].isin(products["product_id"]).all()
)

audit_check(
    "Units link to valid sales",
    units["sale_id"].isin(sales["sale_id"]).all()
)

audit_check(
    "Failure units exist in unit registry",
    failures["unit_id"].isin(units["unit_id"]).all()
)

audit_check(
    "Claim units exist in failure events",
    claims["unit_id"].isin(failures["unit_id"]).all()
)

# -----------------------------------
# 5. Sales quantity reconciliation
# -----------------------------------

units_per_sale = (
    units.groupby("sale_id")
    .size()
    .rename("registered_units")
)

sales_reconciliation = sales.merge(
    units_per_sale,
    on="sale_id",
    how="left"
)

sales_reconciliation["registered_units"] = (
    sales_reconciliation["registered_units"]
    .fillna(0)
)

quantity_match = (
    sales_reconciliation["quantity_sold"]
    == sales_reconciliation["registered_units"]
).all()

audit_check(
    "Sales quantity matches unit registry",
    quantity_match,
    f"Mismatches={(sales_reconciliation['quantity_sold'] != sales_reconciliation['registered_units']).sum()}"
)

# -----------------------------------
# 6. Date validation
# -----------------------------------

audit_check(
    "Installation date not before shipment",
    (units["installation_date"] >= units["shipment_date"]).all()
)

audit_check(
    "Failure date not before installation",
    (failures["failure_date"] >= failures["installation_date"]).all()
)

audit_check(
    "Claim date not before failure date",
    (claims["claim_date"] >= claims["failure_date"]).all()
)

audit_check(
    "Resolution date not before claim date",
    (claims["resolution_date"] >= claims["claim_date"]).all()
)

# -----------------------------------
# 7. Validity checks
# -----------------------------------

audit_check(
    "Sales quantities positive",
    (sales["quantity_sold"] > 0).all()
)

audit_check(
    "Warranty costs non-negative",
    (claims["warranty_cost"] >= 0).all()
)

audit_check(
    "Claim status values valid",
    claims["claim_status"].isin(
        ["Approved", "Rejected"]
    ).all()
)

audit_check(
    "Failure mode values present",
    failures["failure_mode"].notna().all()
)

# -----------------------------------
# 8. Completeness checks
# -----------------------------------

audit_check(
    "Required sales fields complete",
    sales[[
        "sale_id",
        "product_id",
        "region",
        "shipment_date",
        "quantity_sold"
    ]].notna().all().all()
)

audit_check(
    "Required unit fields complete",
    units[[
        "unit_id",
        "sale_id",
        "product_id",
        "shipment_date",
        "installation_date"
    ]].notna().all().all()
)

audit_check(
    "Required claim fields complete",
    claims[[
        "claim_id",
        "unit_id",
        "product_id",
        "failure_date",
        "claim_date",
        "claim_status",
        "warranty_cost"
    ]].notna().all().all()
)

# -----------------------------------
# 9. Missing value profiling
# -----------------------------------

datasets = {
    "product_master": products,
    "sales_transactions": sales,
    "unit_registry": units,
    "failure_events": failures,
    "warranty_claims": claims
}

missingness_reports = []

for dataset_name, df in datasets.items():

    missing_count = df.isna().sum()

    missing_report = pd.DataFrame({
        "dataset": dataset_name,
        "column": df.columns,
        "total_rows": len(df),
        "missing_count": missing_count.values,
        "missing_percentage": (
            missing_count.values / len(df) * 100
            if len(df) > 0
            else 0
        )
    })

    missingness_reports.append(missing_report)

missingness_df = pd.concat(
    missingness_reports,
    ignore_index=True
)

missingness_df.to_csv(
    RAW_DIR / "missing_value_profile.csv",
    index=False
)

print("\n========== MISSING VALUE PROFILE ==========")

print(
    missingness_df.loc[
        missingness_df["missing_count"] > 0
    ]
)

print("\nMissing value profile exported.")

# -----------------------------------
# 10. Final audit report
# -----------------------------------

audit_df = pd.DataFrame(audit_results)

print("\n========== AUDIT SUMMARY ==========")

print(audit_df["status"].value_counts())

print("\nFailed checks:")
print(
    audit_df.loc[
        audit_df["status"] == "FAIL"
    ]
)

audit_df.to_csv(
    RAW_DIR / "data_quality_audit_report.csv",
    index=False
)

print("\nAudit report exported.")
