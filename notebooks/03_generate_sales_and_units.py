import pandas as pd
import numpy as np
from pathlib import Path

# Initialize paths
BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"
sales_path = RAW_DIR / "sales_transactions.csv"
unit_path = RAW_DIR / "unit_registry.csv"

# Setting randomness
rng = np.random.default_rng(42)

# Reading the product master file
products = pd.read_csv(RAW_DIR / "product_master.csv")

# Initializing the date range
sales_months = pd.date_range(
    start="2024-01-01",
    end="2025-12-31",
    freq="MS"
)

# Defining the regions of sales 
regions = ["North", "West", "South", "East"]

# Initializing the sale and unit
sales_records = []
unit_records = []

sale_counter = 1
unit_counter = 1

# Generating the sale data 
for month in sales_months:
    for _, product in products.iterrows():
        for region in regions:
            # Different demand levels for MCB and MCCB
            if product["product_family"] == "MCB":
                base_sales = rng.integers(60, 150)
            else:
                base_sales = rng.integers(15, 55)

            # Simulating seasonality
            month_number = month.month

            if month_number in [3, 4, 10, 11]:
                seasonal_factor = 1.15
            elif month_number in [6, 7]:
                seasonal_factor = 0.90
            else:
                seasonal_factor = 1.00

            quantity = int(base_sales * seasonal_factor)

            # Random shipment day within the month
            days_in_month = month.days_in_month

            shipment_date = (
                month + pd.Timedelta(days=int(rng.integers(0, days_in_month)))
            )

            sale_id = f"SALE{sale_counter:06d}"
            batch_id = f"B{shipment_date:%y%m}_{product['product_id']}_{rng.integers(1, 4)}"

            # Defining sale data 
            sales_records.append({
                "sale_id": sale_id,
                "product_id": product["product_id"],
                "model": product["product_model"],
                "family": product["product_family"],
                "region": region,
                "batch_id": batch_id,
                "shipment_date": shipment_date,
                "quantity_sold": quantity
            })

            # Creating individual unit records
            for _ in range(quantity):
                unit_id = f"VE{unit_counter:08d}"

                unit_records.append({
                    "unit_id": unit_id,
                    "sale_id": sale_id,
                    "product_id": product["product_id"],
                    "model": product["product_model"],
                    "family": product["product_family"],
                    "region": region,
                    "batch_id": batch_id,
                    "shipment_date": shipment_date
                })

                unit_counter += 1

            sale_counter += 1

# Converting into Dataframes
sales_df = pd.DataFrame(sales_records)
units_df = pd.DataFrame(unit_records)

# Saving the files 
if not sales_path.exists() and unit_path.exists():
    sales_df.to_csv(sales_path, index=False)
    units_df.to_csv(unit_path, index=False)
    print("Both files saved successfully!")

else:
    print("The files already exists!")
    user_input = input("Do you want to overwrite the existing file (press any key/'q' to quit):")
    if user_input == "q" or user_input == "Q":
        print("Program executed...")
    else:
        sales_df.to_csv(RAW_DIR / "sales_transactions.csv", index=False)
        units_df.to_csv(RAW_DIR / "unit_registry.csv", index=False)
        print("Both files saved successfully!")

# Basic validations
print("Sales Dataset: ", sales_df.shape)
print("Unit Registry: ", units_df.shape)

print("\nTotal units sold:", sales_df["quantity_sold"].sum())
print("Total registered units:", len(units_df))

print("Sales by family:", sales_df.groupby("product_family")["quantity_sold"].sum())

print("\nUnique units:", units_df["unit_id"].nunique())

print("\nFiles exported successfully.")