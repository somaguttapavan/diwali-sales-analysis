import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# ==========================================
# 1. FILE PATHS
# ==========================================

input_file = Path("data/cleaned/diwali_sales_cleaned.csv")
output_folder = Path("outputs/charts")

output_folder.mkdir(parents=True, exist_ok=True)

# ==========================================
# 2. LOAD CLEANED DATA
# ==========================================

if not input_file.exists():
    print("ERROR: Cleaned dataset not found.")
    print("Run python clean_data.py first.")
    raise SystemExit(1)

df = pd.read_csv(input_file)

print("\n========== EDA STARTED ==========")
print("Rows:", len(df))
print("Columns:", len(df.columns))

# ==========================================
# 3. BASIC SALES ANALYSIS
# ==========================================

print("\n========== SALES SUMMARY ==========")

print("Total recorded sales:", round(df["Amount"].sum(), 2))
print("Average sales amount:", round(df["Amount"].mean(), 2))
print("Median sales amount:", round(df["Amount"].median(), 2))

# ==========================================
# 4. SALES BY GENDER
# ==========================================

print("\n========== SALES BY GENDER ==========")

gender_sales = df.groupby("Gender")["Amount"].agg(
    ["sum", "mean", "count"]
).sort_values("sum", ascending=False)

print(gender_sales)

plt.figure(figsize=(8, 5))
sns.barplot(data=df, x="Gender", y="Amount", estimator=sum, errorbar=None)
plt.title("Total Recorded Sales by Gender")
plt.xlabel("Gender")
plt.ylabel("Total Sales Amount")
plt.tight_layout()
plt.savefig(output_folder / "sales_by_gender.png", dpi=300)
plt.close()

# ==========================================
# 5. SALES BY AGE GROUP
# ==========================================

print("\n========== SALES BY AGE GROUP ==========")

age_sales = df.groupby("Age_Group")["Amount"].sum().sort_values(
    ascending=False
)

print(age_sales)

plt.figure(figsize=(9, 5))
sns.barplot(
    x=age_sales.index,
    y=age_sales.values,
    errorbar=None
)
plt.title("Total Recorded Sales by Age Group")
plt.xlabel("Age Group")
plt.ylabel("Total Sales Amount")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig(output_folder / "sales_by_age_group.png", dpi=300)
plt.close()

# ==========================================
# 6. SALES BY STATE
# ==========================================

print("\n========== TOP 10 STATES BY SALES ==========")

state_sales = df.groupby("State")["Amount"].sum().sort_values(
    ascending=False
).head(10)

print(state_sales)

plt.figure(figsize=(11, 6))
sns.barplot(
    x=state_sales.values,
    y=state_sales.index,
    errorbar=None
)
plt.title("Top 10 States by Recorded Sales")
plt.xlabel("Total Sales Amount")
plt.ylabel("State")
plt.tight_layout()
plt.savefig(output_folder / "top_10_states.png", dpi=300)
plt.close()

# ==========================================
# 7. SALES BY OCCUPATION
# ==========================================

print("\n========== TOP OCCUPATIONS BY SALES ==========")

occupation_sales = df.groupby("Occupation")["Amount"].sum().sort_values(
    ascending=False
)

print(occupation_sales)

plt.figure(figsize=(11, 7))
sns.barplot(
    x=occupation_sales.values,
    y=occupation_sales.index,
    errorbar=None
)
plt.title("Recorded Sales by Occupation")
plt.xlabel("Total Sales Amount")
plt.ylabel("Occupation")
plt.tight_layout()
plt.savefig(output_folder / "sales_by_occupation.png", dpi=300)
plt.close()

# ==========================================
# 8. SALES BY PRODUCT CATEGORY
# ==========================================

print("\n========== PRODUCT CATEGORY SALES ==========")

category_sales = df.groupby("Product_Category")["Amount"].sum().sort_values(
    ascending=False
)

print(category_sales)

plt.figure(figsize=(11, 8))
sns.barplot(
    x=category_sales.values,
    y=category_sales.index,
    errorbar=None
)
plt.title("Recorded Sales by Product Category")
plt.xlabel("Total Sales Amount")
plt.ylabel("Product Category")
plt.tight_layout()
plt.savefig(output_folder / "sales_by_product_category.png", dpi=300)
plt.close()

# ==========================================
# 9. SALES BY STATE AND GENDER
# ==========================================

print("\n========== STATE AND GENDER ANALYSIS ==========")

state_gender = df.pivot_table(
    index="State",
    columns="Gender",
    values="Amount",
    aggfunc="sum",
    fill_value=0
)

print(state_gender.head(10))

# ==========================================
# 10. CORRELATION ANALYSIS
# ==========================================

print("\n========== NUMERICAL CORRELATION ==========")

numeric_columns = [
    column
    for column in ["Age", "Orders", "Amount", "Marital_Status"]
    if column in df.columns
]

correlation = df[numeric_columns].corr()

print(correlation)

plt.figure(figsize=(8, 6))
sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)
plt.title("Numerical Feature Correlation")
plt.tight_layout()
plt.savefig(output_folder / "correlation_heatmap.png", dpi=300)
plt.close()

# ==========================================
# 11. COMPLETION
# ==========================================

print("\n========== EDA COMPLETED ==========")
print("Charts saved in:", output_folder.resolve())