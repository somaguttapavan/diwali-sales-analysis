import os
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL

# --------------------------------------------------
# 1. LOAD DATABASE CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

connection_url = URL.create(
    drivername="postgresql+psycopg2",
    username=os.getenv("DB_USER"),
    password=os.getenv("DB_PASSWORD"),
    host=os.getenv("DB_HOST", "localhost"),
    port=int(os.getenv("DB_PORT", "5432")),
    database=os.getenv("DB_NAME", "diwali_sales_db"),
)

engine = create_engine(connection_url)

# --------------------------------------------------
# 2. LOAD CLEANED DATASET
# --------------------------------------------------

csv_file = BASE_DIR / "data" / "cleaned" / "diwali_sales_cleaned.csv"

if not csv_file.exists():
    raise FileNotFoundError(f"Dataset not found: {csv_file}")

df = pd.read_csv(csv_file)

print("CSV loaded successfully.")
print("Rows:", len(df))
print("Columns:", list(df.columns))

# --------------------------------------------------
# 3. PREPARE COLUMN NAMES
# --------------------------------------------------

df.columns = [
    column.strip().lower()
    for column in df.columns
]

df = df.rename(columns={
    "user_id": "user_id",
    "cust_name": "cust_name",
    "product_id": "product_id",
    "gender": "gender",
    "age_group": "age_group",
    "age": "age",
    "marital_status": "marital_status",
    "state": "state",
    "zone": "zone",
    "occupation": "occupation",
    "product_category": "product_category",
    "orders": "orders",
    "amount": "amount",
})

required_columns = [
    "user_id",
    "cust_name",
    "product_id",
    "gender",
    "age_group",
    "age",
    "marital_status",
    "state",
    "zone",
    "occupation",
    "product_category",
    "orders",
    "amount",
]

missing_columns = set(required_columns) - set(df.columns)

if missing_columns:
    raise ValueError(
        f"Required columns missing from CSV: {sorted(missing_columns)}"
    )

df = df[required_columns].copy()

# --------------------------------------------------
# 4. CONVERT DATA TYPES
# --------------------------------------------------

df["user_id"] = pd.to_numeric(df["user_id"], errors="raise").astype("int64")
df["age"] = pd.to_numeric(df["age"], errors="raise").astype("int64")
df["marital_status"] = (
    pd.to_numeric(df["marital_status"], errors="raise").astype("int64")
)
df["orders"] = pd.to_numeric(df["orders"], errors="raise").astype("int64")
df["amount"] = pd.to_numeric(df["amount"], errors="raise")

# --------------------------------------------------
# 5. INSERT DATA WITHOUT ACCIDENTALLY DUPLICATING IT
# --------------------------------------------------

try:
    with engine.begin() as connection:
        existing_rows = connection.execute(
            text("SELECT COUNT(*) FROM diwali_sales")
        ).scalar_one()

        if existing_rows > 0:
            raise RuntimeError(
                f"The diwali_sales table already contains "
                f"{existing_rows} rows. Import cancelled to prevent duplicates."
            )

        df.to_sql(
            name="diwali_sales",
            con=connection,
            if_exists="append",
            index=False,
            chunksize=1000,
            method="multi",
        )

    print("\nData imported successfully!")

    with engine.connect() as connection:
        row_count = connection.execute(
            text("SELECT COUNT(*) FROM diwali_sales")
        ).scalar_one()

        total_amount = connection.execute(
            text("SELECT SUM(amount) FROM diwali_sales")
        ).scalar_one()

        print("Database rows:", row_count)
        print(f"Total sales amount: {total_amount:,.2f}")

finally:
    engine.dispose()