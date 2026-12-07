"""
ISM2411 Capstone - Finance Analysis
Author: [Hunter Dawson]
Date: [12/6/2026]

Business Questions:
1. [How does the default rate change as credit scores fall?]
2. [Which industries make the bank money, and which lose it?]
3. [Do riskier borrowers pay enough extra interest to cover the losses?]

AI Disclosure: [I used AI to assist with my code and the coding process, and also to check my work. I pasted both the rubric and the capstone guide into Chat GPT to assist with my workflow and using the right code and code structure for my work]
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# --- 1. LOAD ---------
DATA_FILE = "data/capstone_finance.csv"
df = pd.read_csv(DATA_FILE)
print(df.columns.tolist())

print("Raw shape:", df.shape)
print(df.head())
df.info()
print(df.isnull().sum())

# --- 2. CLEAN -------
# Document every decision with a comment explaining WHY.

# Standardize column names
df.columns = df.columns.str.lower().str.replace(" ", "_")

# Drop rows missing essential identifiers
# Reason: application dates are needed for date-based loan analysis
df = df.dropna(subset=["application_date"])

# Parse application_date - handle mixed formats and invalid dates
df["application_date"] = pd.to_datetime(
    df["application_date"], format="mixed", errors="coerce"
) 

# Remove dates that could not be parsed 
# Reason: invalid dates cannot be used in date-based analysis
df = df.dropna(subset=["application_date"])

# Fix loan_amount: strip "$" and ",", convert to float
df["loan_amount"] = df["loan_amount"].astype("string").str.replace("$", "", regex=False)
df["loan_amount"] = df["loan_amount"].str.replace(",", "", regex=False).astype(float)

# Fix profit: strip "$" and "," convert to float
# Keep negative profits because they represent financial losses
df["profit"] = df["profit"].astype("string").str.replace("$", "", regex=False)
df["profit"] = df["profit"].str.replace(",", "", regex=False).astype(float)

# Remove impossible employee values
# Reason: 9999 employees is an invalid placeholder value in this dataset
df = df[df["employees"] != 9999]

# Fill missing credit scores with the median
# Reason: only a small portion of credit scores are missing
df["credit_score"] = df["credit_score"].fillna(df["credit_score"].median())

# Fill missing regions with "Unknown"
# Reason: preserve these loans instead of deleting records with missing regions
df["region"] = df["region"].fillna("Unknown")

# Fix industry typos: standardize case and spaces first
df["industry"] = df["industry"].str.strip().str.title()
print(df["industry"].value_counts())

# Correct industry mispellings found in the dataset
df["industry"] = df["industry"].replace(
    {"Constrction": "Construction", "Resturants": "Restaurants"}
)

print(df["industry"].value_counts())
# Remove duplicates
# Reason: exact duplicate rows would count the same loan more than once
df = df.drop_duplicates()

print("Clean shape", df.shape)
# --- 3. DERIVED COLUMNS ------

df["month"] = df["application_date"].dt.month
df["quarter"] = df["application_date"].dt.quarter
df["year"] = df["application_date"].dt.year

df["loan_amount_thousands"] = df["loan_amount"] / 1000

print(df[["application_date", "month", "quarter", "year", "loan_amount_thousands"]].head())
# --- 4. DESCRIPTIVE SUMMARY ------
print("\nDescriptive stats (clean):")
print(df.describe())

print("\nLoan Amount by Region:")
print(df.groupby("region")["loan_amount"].sum().sort_values(ascending=False))

# --- 5. BUSINESS QUESTION 1 ------
# [How does the default rate change as credit scores fall?]

df["credit_score_range"] = pd.cut(
    df["credit_score"],
    bins=[500, 550, 600, 650, 700, 750, 800, 850]
)

default_by_score = df.groupby("credit_score_range", observed=False).agg(
    total_loans=("loan_status", "count"),
    defaults=("loan_status", lambda x: (x == "Default").sum())
)

default_by_score["default_rate"] = (
    default_by_score["defaults"] / default_by_score["total_loans"] * 100
)

print(default_by_score)



plt.figure(figsize=(10,6))
plt.bar(default_by_score.index.astype(str), default_by_score["default_rate"])

plt.title("Default rate by Credit Score Range")
plt.xlabel("Credit Score Range")
plt.ylabel("Default Rate (%)")
plt.xticks(rotation=45)

plt.tight_layout()
plt.savefig("charts/default_rate_by_credit_score.png", dpi=150, bbox_inches = "tight")
plt.show
# Finding: [The findings show that as the credit scores increase the default rates decrease. You can especially see this from the 600-650 credit scores where the drop in the default rates is the largest drop in the whole graph.]
# --- 6. BUSINESS QUESTION 2 ------
# [Which industries make the bank money, and which lose it?]

industry_profit = df.groupby("industry")["profit"].sum().sort_values(ascending=False)

print("\nTotal Profit by Industry:")
print(industry_profit)


plt.figure(figsize=(10,6))
plt.bar(industry_profit.index, industry_profit.values)

plt.title("Total Profit by Industry")
plt.xlabel("Industry")
plt.ylabel("Total Profit ($)")
plt.xticks(rotation=45)

plt.tight_layout()
plt.savefig("charts/profit_by_industry.png", dpi=150, bbox_inches="tight")
plt.show()

# Finding:[The findings show that the technology business is the most profitable and that we profit the most from them. Unfortunantely, we lose a lot from the restaurants and their loss is greater than any of the profits. This makes it a lot harder for us to profit as a whole.]

# --- 7. BUSINESS QUESTION 3 ------
# [Do riskier borrowers pay enough extra interest to cover the losses?]


risk_analysis = df.groupby("credit_score_range", observed=False).agg(
    total_loans=("loan_status", "count"),
    average_interest_rate=("interest_rate", "mean"),
    average_profit=("profit", "mean"),
    total_profit=("profit", "sum"),
    defaults=("loan_status", lambda x: (x == "Default").sum())
)

risk_analysis["default_rate"] = (
    risk_analysis["defaults"] / risk_analysis["total_loans"] * 100
)

print("\nInterest Rates and Profit by Credit Score:")
print(risk_analysis.to_string())


plt.figure(figsize=(10,6))

plt.scatter(
    risk_analysis["average_interest_rate"],
    risk_analysis["average_profit"]
    )

for score_range in risk_analysis.index:
    plt.annotate(
        str(score_range),
        (
            risk_analysis.loc[score_range, "average_interest_rate"],
            risk_analysis.loc[score_range, "average_profit"]
        )
    )
plt.title("Average Interest Rate vs. Average Profit by Credit Score")
plt.xlabel("Average Interest Rate (%)")
plt.ylabel("Average Profit per Loan ($)")

plt.tight_layout()
plt.savefig("charts/interest_rate_vs_profit.png", dpi=150, bbox_inches="tight")
plt.show()


# Finding: [What I noticed from the data is that there is a negative correlation between the average interest rate and the average profit per loan. The graph shows a downward slope with the exception of one outlier, showing that the higher the interest rate tends to be the lower the profit for the bank.]
# --- 8. SAVE CLEAN DATA ------
df.to_csv("data/clean_data.csv", index=False)
print("\nCapstone complete. Clean data saved to data/clean_data.csv")
