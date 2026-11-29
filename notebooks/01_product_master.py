import pandas as pd
from pathlib import Path

# VoltEdge Electrical Systems
# All product specifications are fictional
# and created for this portfolio project.

path = Path("./data/raw/product_master.csv")

products = [
    {
        "product_id": "VE-MCB-016",
        "product_model": "MCB-16",
        "product_family": "MCB",
        "rated_current_A": 16,
        "rated_voltage_V": 230,
        "breaking_capacity_kA": 6,
        "warranty_months": 24
    },
    {
        "product_id": "VE-MCB-032",
        "product_model": "MCB-32",
        "product_family": "MCB",
        "rated_current_A": 32,
        "rated_voltage_V": 230,
        "breaking_capacity_kA": 6,
        "warranty_months": 24
    },
    {
        "product_id": "VE-MCB-063",
        "product_model": "MCB-63",
        "product_family": "MCB",
        "rated_current_A": 63,
        "rated_voltage_V": 230,
        "breaking_capacity_kA": 6,
        "warranty_months": 24
    },
    {
        "product_id": "VE-MCCB-100",
        "product_model": "MCCB-100",
        "product_family": "MCCB",
        "rated_current_A": 100,
        "rated_voltage_V": 415,
        "breaking_capacity_kA": 25,
        "warranty_months": 36
    },
    {
        "product_id": "VE-MCCB-250",
        "product_model": "MCCB-250",
        "product_family": "MCCB",
        "rated_current_A": 250,
        "rated_voltage_V": 415,
        "breaking_capacity_kA": 36,
        "warranty_months": 36
    },
    {
        "product_id": "VE-MCCB-400",
        "product_model": "MCCB-400",
        "product_family": "MCCB",
        "rated_current_A": 400,
        "rated_voltage_V": 415,
        "breaking_capacity_kA": 50,
        "warranty_months": 36
    }
]

df_products = pd.DataFrame(products)

# Basic data validation
print("Dataset shape", df_products.shape)
print("Product family distribution:")
print(df_products["product_family"].value_counts())

print("Product Master:")
print(df_products)

# Export

if not path.exists():
    df_products.to_csv(path, index=False)
    print("File is successfully saved!")
else:
    print("File already exists!")
    user_input = input("Do you want to overwrite the existing file (press any key/'q' to quit): ")
    if user_input == "q" or user_input == "Q":
        print("Program executed...")
    else:
        df_products.to_csv(path, index=False)
        print("File is successfully saved!")