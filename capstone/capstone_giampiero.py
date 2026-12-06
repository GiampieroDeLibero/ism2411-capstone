"""
ISM2411 Capstone: Small-Business Loan Portfolio
Author: Giampiero De Libero
Run from this folder:  python capstone_giampiero.py

Section structure follows the required capstone skeleton.
"""

import os

import matplotlib.pyplot as plt
import pandas as pd

os.makedirs("charts", exist_ok=True)


# ===========================================================================
# 1. LOAD
# ===========================================================================
df = pd.read_csv("data/capstone_finance.csv")
print(df.head())
df.info()
print(df.isnull().sum())

# Data quality issues I found (M13 checkpoint):
# 1.
# 2.
# 3.


# ===========================================================================
# 2. CLEAN
# (column names, dates, money text, negatives, typos, missing values,
#  duplicates, impossible values - comment the business reason for each)
# ===========================================================================


# ===========================================================================
# 3. DERIVED COLUMNS
# ===========================================================================


# ===========================================================================
# 4. DESCRIPTIVE SUMMARY
# ===========================================================================


# ===========================================================================
# 5. BUSINESS QUESTION 1:
# ===========================================================================
# Finding:


# ===========================================================================
# 6. BUSINESS QUESTION 2:
# ===========================================================================
# Finding:


# ===========================================================================
# 7. BUSINESS QUESTION 3:
# ===========================================================================
# Finding:


# ===========================================================================
# 8. SAVE CLEAN DATA
# ===========================================================================
# df.to_csv("data/clean_data.csv", index=False)
