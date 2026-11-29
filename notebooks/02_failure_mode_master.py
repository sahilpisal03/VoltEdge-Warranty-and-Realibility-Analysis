import pandas as pd
from pathlib import Path

# VoltEdge Electrical Systems
# Fictional training dataset - not real product test data

path = Path("./data/raw/failure_mode_master.csv")

failure_modes = [
    {
        "failure_mode_id": "FM001",
        "failure_mode": "Contact overheating",
        "component": "Electrical contacts",
        "failure_effect": "Thermal damage",
        "potential_cause": "High contact resistance",
        "severity": 9,
        "occurrence": 5,
        "detection": 7
    },
    {
        "failure_mode_id": "FM002",
        "failure_mode": "Nuisance tripping",
        "component": "Trip mechanism",
        "failure_effect": "Unwanted power interruption",
        "potential_cause": "Incorrect trip characteristics",
        "severity": 6,
        "occurrence": 6,
        "detection": 4
    },
    {
        "failure_mode_id": "FM003",
        "failure_mode": "Failure to trip",
        "component": "Trip mechanism",
        "failure_effect": "Protection not provided",
        "potential_cause": "Trip mechanism malfunction",
        "severity": 10,
        "occurrence": 3,
        "detection": 8
    },
    {
        "failure_mode_id": "FM004",
        "failure_mode": "Insulation degradation",
        "component": "Insulation system",
        "failure_effect": "Electrical isolation compromised",
        "potential_cause": "Material degradation",
        "severity": 9,
        "occurrence": 4,
        "detection": 6
    },
    {
        "failure_mode_id": "FM005",
        "failure_mode": "Mechanical failure",
        "component": "Operating mechanism",
        "failure_effect": "Switching unavailable",
        "potential_cause": "Mechanical wear",
        "severity": 7,
        "occurrence": 5,
        "detection": 5
    },
    {
        "failure_mode_id": "FM006",
        "failure_mode": "Terminal connection problem",
        "component": "Terminal assembly",
        "failure_effect": "Intermittent connection",
        "potential_cause": "Improper connection",
        "severity": 8,
        "occurrence": 5,
        "detection": 6
    }
]

df_fmea = pd.DataFrame(failure_modes)

# Calculate the risk priority number
df_fmea["RPN"] = (
    df_fmea["severity"] * df_fmea["occurrence"] * df_fmea["detection"]
)

# Rank failure modes by RPN number
df_fmea["RPN_Rank"] = (
    df_fmea["RPN"].rank(method="dense", ascending=False).astype(int)
)

# Sorting the data by RPN Rank
df_fmea = df_fmea.sort_values(by="RPN_Rank")

# Validating rating ranges
rating_columns = ["severity", "occurrence", "detection"]

assert df_fmea[rating_columns].apply(lambda col: col.between(1, 10).all()).all()

assert df_fmea["failure_mode_id"].is_unique

# Quick check 
print("FMEA Analysis:")
print(
    df_fmea[
        ["failure_mode", "severity", "occurrence",
         "detection", "RPN", "RPN_Rank"]
    ].to_string(index=False)
)

# Saving to csv
if not path.exists():
    df_fmea.to_csv(path, index=False)
    print("File is successfully saved!")

else:
    print("File already exists!")
    user_input = input("Do you want to overwrite the existing file (press any key/'q' to quit): ")
    if user_input == "q" or user_input == "Q":
        print("Program executed...")
    else:
        df_fmea.to_csv(path, index=False)
        print("File is successfully saved!") 