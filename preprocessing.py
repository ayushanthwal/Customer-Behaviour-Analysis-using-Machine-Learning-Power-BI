import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler

# -------------------------------
# 1. Load Dataset
# -------------------------------
df = pd.read_csv("retail_dataset_large.csv")

# -------------------------------
# 2. Basic Understanding
# -------------------------------
print("Shape:", df.shape)
print("\nInfo:")
print(df.info())
print("\nDescription:")
print(df.describe())

# -------------------------------
# 3. Handle Missing Values
# -------------------------------
print("\nMissing Values:\n", df.isnull().sum())

# Fill missing values (if any)
df.fillna(method='ffill', inplace=True)

# -------------------------------
# 4. Convert Date Column
# -------------------------------
df['Purchase_Date'] = pd.to_datetime(df['Purchase_Date'])

# -------------------------------
# 5. Feature Engineering
# -------------------------------

# Extract Year & Month
df['Year'] = df['Purchase_Date'].dt.year
df['Month'] = df['Purchase_Date'].dt.month

# Total Spend
df['Total_Spend'] = df['Purchase_Amount'] * df['Quantity']

# -------------------------------
# 6. Encode Categorical Variables
# -------------------------------
le = LabelEncoder()

df['Gender'] = le.fit_transform(df['Gender'])
df['Product_Category'] = le.fit_transform(df['Product_Category'])
df['Payment_Mode'] = le.fit_transform(df['Payment_Mode'])

# -------------------------------
# 7. SAVE UN-SCALED DATA (IMPORTANT)
# -------------------------------
df.to_csv("retail_clean_unscaled.csv", index=False)

# -------------------------------
# 8. Feature Scaling (for ML only)
# -------------------------------
scaler = StandardScaler()

numerical_cols = [
    'Age', 
    'Annual_Income', 
    'Spending_Score', 
    'Purchase_Amount', 
    'Quantity', 
    'Total_Spend'
]

df_scaled = df.copy()
df_scaled[numerical_cols] = scaler.fit_transform(df[numerical_cols])

# Save scaled dataset
df_scaled.to_csv("retail_clean_scaled.csv", index=False)

# -------------------------------
# 9. Final Output
# -------------------------------
print("\nUnscaled Dataset Preview:\n")
print(df.head())

print("\nScaled Dataset Preview:\n")
print(df_scaled.head())

print("\n✅ Data preprocessing completed successfully!")