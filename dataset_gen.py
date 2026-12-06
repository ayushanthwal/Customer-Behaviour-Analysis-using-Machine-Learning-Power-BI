import pandas as pd
import numpy as np
import random
from datetime import datetime, timedelta

# Set seed for reproducibility
np.random.seed(42)

# Number of rows (change this to 5000, 10000, etc.)
n = 2000

# Sample data
customer_ids = [f"CUST{1000+i}" for i in range(n)]
ages = np.random.randint(18, 65, n)
genders = np.random.choice(['Male', 'Female'], n)
income = np.random.randint(20000, 150000, n)
spending_score = np.random.randint(1, 100, n)

product_categories = ['Electronics', 'Clothing', 'Groceries', 'Home Decor', 'Sports', 'Beauty']
payment_modes = ['UPI', 'Credit Card', 'Debit Card', 'Cash']

# Generate random dates
start_date = datetime(2022, 1, 1)
dates = [start_date + timedelta(days=random.randint(0, 900)) for _ in range(n)]

# Purchase amount based on income & spending score
purchase_amount = (income * (spending_score / 100)) * np.random.uniform(0.2, 0.8, n)

# Quantity
quantity = np.random.randint(1, 5, n)

# Build dataframe
df = pd.DataFrame({
    'Customer_ID': customer_ids,
    'Age': ages,
    'Gender': genders,
    'Annual_Income': income,
    'Spending_Score': spending_score,
    'Product_Category': np.random.choice(product_categories, n),
    'Payment_Mode': np.random.choice(payment_modes, n),
    'Purchase_Amount': purchase_amount.round(2),
    'Quantity': quantity,
    'Purchase_Date': dates
})

# Save to CSV
df.to_csv('retail_dataset_large.csv', index=False)

print("Dataset generated successfully!")
print(df.head())