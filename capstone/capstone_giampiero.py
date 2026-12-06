"""
ISM2411 Capstone: Small-Business Loan Portfolio
Author: Giampiero De Libero
Run from the repo:  python capstone/capstone_giampiero.py
                    (or from inside capstone/:  python capstone_giampiero.py)

Raw data:   data/capstone_finance.csv
Outputs:    charts/q1-q4 PNGs, data/clean_data.csv

Section structure follows the required capstone skeleton.
"""

import os

import matplotlib.pyplot as plt
import pandas as pd

# Paths are built from this file's location, so the script runs from any
# folder on a fresh download of the repo (no hardcoded paths).
BASE = os.path.dirname(os.path.abspath(__file__))
RAW_PATH = os.path.join(BASE, "data", "capstone_finance.csv")
CLEAN_PATH = os.path.join(BASE, "data", "clean_data.csv")
CHART_DIR = os.path.join(BASE, "charts")
os.makedirs(CHART_DIR, exist_ok=True)

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 20)

BLUE, LIGHT, RED = "#1f6f8b", "#a5c8d6", "#b02e2e"


def money(ax, axis="y"):
    """Format an axis as dollars."""
    fmt = plt.FuncFormatter(lambda v, _: f"-${abs(v):,.0f}" if v < 0 else f"${v:,.0f}")
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(fmt)


def save(fig, name):
    """Checklist: tight_layout, savefig at dpi=150 BEFORE show."""
    fig.tight_layout()
    fig.savefig(os.path.join(CHART_DIR, name), dpi=150, bbox_inches="tight")
    plt.show()
    plt.close(fig)


# ===========================================================================
# 1. LOAD
# ===========================================================================
df = pd.read_csv(RAW_PATH)
print("Raw shape:", df.shape)
print(df.head())
df.info()
print("\nMissing values per column:")
print(df.isnull().sum())

# Data quality issues found:
# 1. Column names have capitals and spaces ("Loan Amount").
# 2. Application Date mixes formats (2025-03-14, 03/14/2025, "March 14 2025")
#    and has junk text ("unknown", "pending", "TBD") plus blanks.
# 3. Loan Amount and Profit are stored as text with "$" and commas.
# 4. Profit has negative values (loan losses on defaults) - meaningful, keep.
# 5. Industry has typos and inconsistent case ("Resturants", "constrction",
#    "retail"), which would split one industry into several groups.
# 6. Region is blank for some loans; Credit Score is missing for some loans.
# 7. Employees has impossible values: 9999 (placeholder) and 0.
# 8. Exact duplicate rows exist.


# ===========================================================================
# 2. CLEAN
# ===========================================================================
start_rows = len(df)

# 2a. Column names -> lowercase_with_underscores, so code is easy to type
df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")
print("\nColumns:", list(df.columns))

# 2b. Exact duplicates: the same loan recorded twice would double-count its
#     amount and profit, so remove them first.
dupes = df.duplicated().sum()
df = df.drop_duplicates()
print(f"Removed {dupes} duplicate rows")

# 2c. Dates: format="mixed" reads each row on its own, so all three formats
#     parse. Text like "pending" is not a date and becomes NaT. Loans without
#     a valid application date can't be placed in time, so they're dropped.
df["application_date"] = pd.to_datetime(df["application_date"], format="mixed", errors="coerce")
bad_dates = df["application_date"].isna().sum()
df = df.dropna(subset=["application_date"])
print(f"Dropped {bad_dates} rows with missing/unreadable dates")

# 2d. Money text -> numbers. "$56,500.00" -> 56500.0 and "-$1,624.82" -> -1624.82.
#     Negative profit = the bank lost money on that loan (usually a default),
#     so negatives are real and are kept.
for col in ["loan_amount", "profit"]:
    df[col] = (df[col].astype(str)
                 .str.replace("$", "", regex=False)
                 .str.replace(",", "", regex=False)
                 .str.strip())
    df[col] = pd.to_numeric(df[col], errors="coerce")

# 2e. Industry typos: standardize case/spacing, then fix known misspellings,
#     so each industry is counted as one group.
df["industry"] = df["industry"].astype(str).str.strip().str.title()
df["industry"] = df["industry"].replace({
    "Resturants": "Restaurants",
    "Constrction": "Construction",
})
print("\nIndustries after cleaning:")
print(df["industry"].value_counts())

# 2f. Missing region: label "Unknown" instead of dropping - the loan and its
#     profit are real and still count in portfolio totals. "Unknown" is left
#     out of the regional comparison (Q4) because it isn't a territory.
df["region"] = df["region"].fillna("Unknown").str.strip()

# 2g. Missing credit score: left as missing (NaN). Filling with an average
#     would invent a credit profile and bias the credit-score analysis (Q1),
#     so those loans are simply excluded from Q1 but kept everywhere else.
df["credit_score"] = pd.to_numeric(df["credit_score"], errors="coerce")
print(f"\nLoans without a credit score (kept, excluded from Q1): {df['credit_score'].isna().sum()}")

# 2h. Impossible values: 9999 employees is a placeholder, and a business
#     with 0 employees can't operate. Both become missing; the loans stay,
#     since employees isn't needed for the business questions.
bad_emp = df["employees"].isin([0, 9999]).sum()
df.loc[df["employees"].isin([0, 9999]), "employees"] = pd.NA
print(f"Set {bad_emp} impossible employee counts to missing")

# 2i. Loan status: trim stray spaces so groups match exactly
df["loan_status"] = df["loan_status"].astype(str).str.strip()

print(f"\nRows: {start_rows:,} raw -> {len(df):,} after cleaning")


# ===========================================================================
# 3. DERIVED COLUMNS
# ===========================================================================
# 1 if the loan defaulted, else 0 - averaging it gives the default rate
df["is_default"] = (df["loan_status"] == "Default").astype(int)

# Standard FICO credit bands
df["credit_band"] = pd.cut(
    df["credit_score"],
    bins=[0, 579, 669, 739, 799, 850],
    labels=["Poor (<580)", "Fair (580-669)", "Good (670-739)",
            "Very Good (740-799)", "Exceptional (800+)"],
)

# Profit as a % of the amount lent (return on the loan)
df["profit_margin_pct"] = df["profit"] / df["loan_amount"] * 100

# Interest-rate bands for Q3
df["rate_band"] = pd.cut(
    df["interest_rate"],
    bins=[0, 8, 10, 12, 14, 100],
    labels=["<8%", "8-10%", "10-12%", "12-14%", "14%+"],
)

df["application_month"] = df["application_date"].dt.month


# ===========================================================================
# 4. DESCRIPTIVE SUMMARY
# ===========================================================================
print("\n=== Descriptive summary ===")
print(df[["loan_amount", "interest_rate", "term_months", "credit_score",
          "employees", "profit"]].describe().round(2))
print("\nLoan status counts:")
print(df["loan_status"].value_counts())
print(f"\nTotal lent:          ${df['loan_amount'].sum():,.2f}")
print(f"Total bank profit:   ${df['profit'].sum():,.2f}")
print(f"Overall default rate: {df['is_default'].mean():.1%}")


# ===========================================================================
# 5. BUSINESS QUESTION 1:
#    How does a borrower's credit score affect the likelihood of defaulting
#    on a small-business loan?
#    Chart: bar chart - credit bands are ordered categories, and we compare
#    one rate (default %) across them.
# ===========================================================================
q1 = (df.dropna(subset=["credit_band"])
        .groupby("credit_band", observed=True)
        .agg(loans=("is_default", "size"), defaults=("is_default", "sum"),
             default_rate=("is_default", "mean"),
             avg_profit=("profit", "mean")))
q1["default_rate_pct"] = (q1["default_rate"] * 100).round(1)
print("\n=== Q1: Default rate by credit score band ===")
print(q1[["loans", "defaults", "default_rate_pct", "avg_profit"]].round(2))

fig, ax = plt.subplots(figsize=(9, 5))
ax.bar(q1.index.astype(str), q1["default_rate_pct"], color=BLUE)
for i, v in enumerate(q1["default_rate_pct"]):
    ax.text(i, v + 0.3, f"{v:.1f}%", ha="center")
ax.axhline(df["is_default"].mean() * 100, color="gray", linestyle="--", label="Portfolio average")
ax.set_title("Default Rate by Borrower Credit Score Band")
ax.set_xlabel("Credit Score Band")
ax.set_ylabel("Default Rate (%)")
ax.legend()
save(fig, "q1_default_rate_by_credit_score.png")

# Finding:


# ===========================================================================
# 6. BUSINESS QUESTION 2:
#    Which industries generate the highest profits for the bank, and which
#    industries experience the greatest financial losses?
#    Chart: bar chart - compares average profit across industries; sorted so
#    the best and worst stand out.
# ===========================================================================
q2 = (df.groupby("industry")
        .agg(loans=("profit", "size"), total_profit=("profit", "sum"),
             avg_profit=("profit", "mean"),
             total_losses=("profit", lambda s: s[s < 0].sum()),
             default_rate=("is_default", "mean"))
        .sort_values("avg_profit", ascending=False))
q2["default_rate_pct"] = (q2["default_rate"] * 100).round(1)
print("\n=== Q2: Profit by industry ===")
print(q2.drop(columns="default_rate").round(2))

fig, ax = plt.subplots(figsize=(10, 5))
colors = [BLUE if v >= 0 else RED for v in q2["avg_profit"]]
ax.bar(q2.index, q2["avg_profit"], color=colors)
ax.axhline(0, color="black", linewidth=0.8)
ax.set_title("Average Bank Profit per Loan by Industry")
ax.set_xlabel("Industry")
ax.set_ylabel("Average Profit per Loan ($)")
money(ax)
plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
save(fig, "q2_profit_by_industry.png")

# Finding:


# ===========================================================================
# 7. BUSINESS QUESTION 3:
#    Are higher interest rates enough to compensate the bank for lending to
#    riskier borrowers?
#    Chart: scatter plot - shows the relationship between two numbers
#    (interest rate vs. profit) for every loan; defaults are colored red so
#    the losses are visible. The table below summarizes it by rate band.
# ===========================================================================
q3 = (df.groupby("rate_band", observed=True)
        .agg(loans=("profit", "size"), default_rate=("is_default", "mean"),
             avg_profit=("profit", "mean"), total_profit=("profit", "sum"),
             avg_margin_pct=("profit_margin_pct", "mean")))
q3["default_rate_pct"] = (q3["default_rate"] * 100).round(1)
print("\n=== Q3: Interest rate vs. defaults and profit ===")
print(q3.drop(columns="default_rate").round(2))
corr = df["interest_rate"].corr(df["profit"])
print(f"Correlation between interest rate and profit: {corr:.3f}")

fig, ax = plt.subplots(figsize=(9, 5.5))
ok = df[df["is_default"] == 0]
bad = df[df["is_default"] == 1]
ax.scatter(ok["interest_rate"], ok["profit"], s=10, alpha=0.35, color=BLUE, label="Not defaulted")
ax.scatter(bad["interest_rate"], bad["profit"], s=10, alpha=0.5, color=RED, label="Defaulted")
ax.axhline(0, color="black", linewidth=0.8)
ax.set_title("Interest Rate vs. Bank Profit per Loan")
ax.set_xlabel("Interest Rate (%)")
ax.set_ylabel("Profit per Loan ($)")
money(ax)
ax.legend()
save(fig, "q3_interest_rate_vs_profit.png")

# Finding:


# ===========================================================================
# 8. BUSINESS QUESTION 4:
#    Which Florida region has the strongest small-business loan portfolio
#    performance?
#    Chart: two side-by-side bar charts - total profit and default rate use
#    different units, so each gets its own axis, with regions in the same order.
# ===========================================================================
q4 = (df[df["region"] != "Unknown"]
        .groupby("region")
        .agg(loans=("profit", "size"), avg_loan=("loan_amount", "mean"),
             total_profit=("profit", "sum"), avg_profit=("profit", "mean"),
             default_rate=("is_default", "mean"))
        .sort_values("total_profit", ascending=False))
q4["default_rate_pct"] = (q4["default_rate"] * 100).round(1)
print("\n=== Q4: Portfolio performance by region ===")
print(q4.drop(columns="default_rate").round(2))

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
ax1.bar(q4.index, q4["total_profit"],
        color=[BLUE if v >= 0 else RED for v in q4["total_profit"]])
ax1.axhline(0, color="black", linewidth=0.8)
ax1.set_title("Total Bank Profit by Region")
ax1.set_xlabel("Region")
ax1.set_ylabel("Total Profit ($)")
money(ax1)
ax2.bar(q4.index, q4["default_rate_pct"], color=LIGHT)
ax2.set_title("Default Rate by Region")
ax2.set_xlabel("Region")
ax2.set_ylabel("Default Rate (%)")
for ax in (ax1, ax2):
    plt.setp(ax.get_xticklabels(), rotation=15, ha="right")
fig.suptitle("Florida Small-Business Loan Portfolio by Region")
save(fig, "q4_region_performance.png")

# Finding:


# ===========================================================================
# 9. SAVE CLEAN DATA
# ===========================================================================
df.to_csv(CLEAN_PATH, index=False)
check = pd.read_csv(CLEAN_PATH, parse_dates=["application_date"])
print(f"\nSaved {CLEAN_PATH} - {check.shape[0]:,} rows x {check.shape[1]} columns")
