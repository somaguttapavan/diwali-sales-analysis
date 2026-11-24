import pandas as pd
from pathlib import Path

# ==========================================
# 1. FILE PATHS
# ==========================================

input_file = Path("data/raw/Diwali Sales Data.csv")
output_folder = Path("data/cleaned")
output_file = output_folder / "diwali_sales_cleaned.csv"

# ==========================================
# 2. CHECK DATASET
# ==========================================

if not input_file.exists():
    print("ERROR: Dataset not found:", input_file.resolve())
    raise SystemExit(1)

# ==========================================
# 3. LOAD DATASET
# ==========================================

df = None

for encoding in ["utf-8", "cp1252", "latin1"]:
    try:
        df = pd.read_csv(input_file, encoding=encoding)
        print("Dataset loaded using:", encoding)
        break
    except UnicodeDecodeError:
        continue

if df is None:
    print("ERROR: Unable to read the CSV file.")
    raise SystemExit(1)

# ==========================================
# 4. INITIAL SUMMARY
# ==========================================

print("\n========== BEFORE CLEANING ==========")
print("Rows:", len(df))
print("Columns:", len(df.columns))
print("Duplicate rows:", df.duplicated().sum())
print("Missing values:", df.isnull().sum().sum())

# ==========================================
# 5. CLEAN COLUMN NAMES
# ==========================================

df.columns = (
    df.columns
    .str.strip()
    .str.replace(" ", "_")
)

print("\nColumns after standardization:")
print(df.columns.tolist())

# ==========================================
# 6. REMOVE COMPLETELY EMPTY COLUMNS
# ==========================================

empty_columns = [
    column
    for column in df.columns
    if df[column].isnull().all()
]

df.drop(columns=empty_columns, inplace=True)

print("\nRemoved empty columns:", empty_columns)

# ==========================================
# 7. REMOVE DUPLICATE ROWS
# ==========================================

duplicates_before = df.duplicated().sum()

df.drop_duplicates(inplace=True)

print("Duplicate rows removed:", duplicates_before)

# ==========================================
# 8. HANDLE MISSING AMOUNT VALUES
# ==========================================

if "Amount" in df.columns:
    missing_amount = df["Amount"].isnull().sum()

    print("\nMissing Amount values:", missing_amount)

    # Preserve rows with missing amounts for investigation.
    # Do not invent sales amounts.
    if missing_amount > 0:
        print(
            "Rows with missing Amount will be saved separately "
            "for investigation."
        )

        missing_folder = Path("data/cleaned")
        missing_folder.mkdir(parents=True, exist_ok=True)

        missing_file = (
            missing_folder / "rows_missing_amount.csv"
        )

        df[df["Amount"].isnull()].to_csv(
            missing_file,
            index=False,
            encoding="utf-8-sig"
        )

        print("Saved missing-amount records to:", missing_file)

        # Exclude records with unknown Amount from sales analysis.
        df = df.dropna(subset=["Amount"]).copy()

# ==========================================
# 9. STANDARDIZE TEXT VALUES
# ==========================================

text_columns = df.select_dtypes(
    include=["object", "str"]
).columns

for column in text_columns:
    df[column] = df[column].str.strip()

# ==========================================
# 10. SAVE CLEANED DATASET
# ==========================================

output_folder.mkdir(parents=True, exist_ok=True)

df.to_csv(
    output_file,
    index=False,
    encoding="utf-8-sig"
)

# ==========================================
# 11. FINAL SUMMARY
# ==========================================

print("\n========== AFTER CLEANING ==========")
print("Rows:", len(df))
print("Columns:", len(df.columns))
print("Duplicate rows:", df.duplicated().sum())
print("Missing values:", df.isnull().sum().sum())

print("\nRemaining missing values:")
print(df.isnull().sum()[df.isnull().sum() > 0])

print("\nCleaned dataset saved to:")
print(output_file.resolve())

print("\n========== CLEANING COMPLETED ==========")