import pandas as pd
from pathlib import Path

# 1. Dataset path
file = Path("data/raw/Diwali Sales Data.csv")

# 2. Check whether the dataset exists
if not file.exists():
    print("ERROR: Dataset not found!")
    print("Expected path:", file.resolve())
    raise SystemExit(1)

# 3. Load CSV using a compatible encoding
df = None

for encoding in ["utf-8", "cp1252", "latin1"]:
    try:
        df = pd.read_csv(file, encoding=encoding)
        print("Dataset loaded successfully!")
        print("Encoding used:", encoding)
        break
    except UnicodeDecodeError:
        continue
    except Exception as error:
        print("Error loading dataset:", error)
        raise SystemExit(1)

if df is None:
    print("ERROR: Could not read the CSV file.")
    raise SystemExit(1)

# 4. Dataset information
print("\n========== DATASET INFORMATION ==========")
print("Dataset:", file.name)
print("Rows:", df.shape[0])
print("Columns:", df.shape[1])

# 5. Column names
print("\n========== COLUMN NAMES ==========")
print(df.columns.tolist())

# 6. Data types
print("\n========== DATA TYPES ==========")
print(df.dtypes)

# 7. Missing values
print("\n========== MISSING VALUES ==========")
print(df.isnull().sum())
print("Total missing values:", df.isnull().sum().sum())

# 8. Duplicate records
print("\n========== DUPLICATE CHECK ==========")
print("Duplicate rows:", df.duplicated().sum())

# 9. Numerical summary
print("\n========== NUMERICAL SUMMARY ==========")
print(df.describe())

# 10. Customer analysis
customer_columns = [
    "Gender",
    "Age Group",
    "State",
    "Occupation",
    "Marital_Status"
]

for column in customer_columns:
    if column in df.columns:
        print(f"\n========== {column.upper()} DISTRIBUTION ==========")
        print(df[column].value_counts(dropna=False))

# 11. Product category analysis
if "Product_Category" in df.columns:
    print("\n========== PRODUCT CATEGORY DISTRIBUTION ==========")
    print(df["Product_Category"].value_counts(dropna=False))

# 12. Sales summary
print("\n========== SALES SUMMARY ==========")

if "Orders" in df.columns:
    print("Total orders:", df["Orders"].sum())

if "Amount" in df.columns:
    print("Total sales amount:", round(df["Amount"].sum(), 2))
    print("Average sales amount:", round(df["Amount"].mean(), 2))
    print("Median sales amount:", round(df["Amount"].median(), 2))
    print("Minimum sales amount:", df["Amount"].min())
    print("Maximum sales amount:", df["Amount"].max())

# 13. Top 10 states by sales
if "State" in df.columns and "Amount" in df.columns:
    print("\n========== TOP 10 STATES BY SALES ==========")

    state_sales = (
        df.groupby("State")["Amount"]
        .sum()
        .sort_values(ascending=False)
        .head(10)
    )

    print(state_sales)

# 14. Top 10 product categories by sales
if "Product_Category" in df.columns and "Amount" in df.columns:
    print("\n========== TOP 10 PRODUCT CATEGORIES BY SALES ==========")

    category_sales = (
        df.groupby("Product_Category")["Amount"]
        .sum()
        .sort_values(ascending=False)
        .head(10)
    )

    print(category_sales)

# 15. Sample records
print("\n========== FIRST 10 RECORDS ==========")
print(df.head(10).to_string(index=False))

print("\n========== INSPECTION COMPLETED ==========")