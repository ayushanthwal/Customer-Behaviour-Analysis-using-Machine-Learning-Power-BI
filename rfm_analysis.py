#PBL/RFM_ANALYSIS.PY

import pandas as pd
from datetime import datetime

# -------------------------------
# 1. Load Unscaled Dataset
# -------------------------------
df = pd.read_csv("retail_clean_unscaled.csv")

# Convert date
df['Purchase_Date'] = pd.to_datetime(df['Purchase_Date'])

# -------------------------------
# 2. Create Snapshot Date
# -------------------------------
snapshot_date = df['Purchase_Date'].max() + pd.Timedelta(days=1)

# -------------------------------
# 3. RFM Calculation
# -------------------------------
rfm = df.groupby('Customer_ID').agg({
    'Purchase_Date': lambda x: (snapshot_date - x.max()).days,  # Recency
    'Customer_ID': 'count',                                   # Frequency
    'Total_Spend': 'sum'                                      # Monetary
})

rfm.columns = ['Recency', 'Frequency', 'Monetary']

print("\nRFM Table:\n")
print(rfm.head())

# -------------------------------
# 4. RFM Scoring (1–4 scale)
# -------------------------------
rfm['R_score'] = pd.qcut(rfm['Recency'], 4, labels=[4,3,2,1])
rfm['F_score'] = pd.qcut(rfm['Frequency'].rank(method='first'), 4, labels=[1,2,3,4])
rfm['M_score'] = pd.qcut(rfm['Monetary'], 4, labels=[1,2,3,4])

# Combine scores
rfm['RFM_Score'] = rfm['R_score'].astype(str) + rfm['F_score'].astype(str) + rfm['M_score'].astype(str)

# -------------------------------
# 5. Customer Segmentation
# -------------------------------
def segment(row):
    if row['RFM_Score'] == '444':
        return 'Best Customers'
    elif row['F_score'] == 4:
        return 'Loyal Customers'
    elif row['R_score'] == 4:
        return 'Recent Customers'
    elif row['M_score'] == 4:
        return 'Big Spenders'
    else:
        return 'Average Customers'

rfm['Segment'] = rfm.apply(segment, axis=1)

# -------------------------------
# 6. Output
# -------------------------------
print("\nSegment Distribution:\n")
print(rfm['Segment'].value_counts())

# Save file
rfm.to_csv("rfm_output.csv")

print("\n RFM Analysis Completed!")