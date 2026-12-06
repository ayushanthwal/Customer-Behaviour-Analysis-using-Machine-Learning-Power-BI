import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules

# -------------------------------
# 1. Load Dataset
# -------------------------------
df = pd.read_csv("retail_clean_unscaled.csv")

# -------------------------------
# 2. Create Transaction Format (FORCED BASKETS)
# -------------------------------

# Create artificial baskets (group every 5 rows as one transaction)
df['Transaction_ID'] = df.index // 5

basket = df.groupby(['Transaction_ID', 'Product_Category'])['Quantity'] \
           .sum().unstack().fillna(0)

# Convert to boolean
basket = basket > 0

# -------------------------------
# 3. Apply Apriori
# -------------------------------
frequent_items = apriori(basket, min_support=0.005, use_colnames=True)

# -------------------------------
# 4. Generate Association Rules
# -------------------------------
rules = association_rules(frequent_items, metric="confidence", min_threshold=0.1)

# -------------------------------
# 5. Output
# -------------------------------
print("\nFrequent Itemsets:\n")
print(frequent_items.head(10))

if rules.empty:
    print("\n⚠️ No strong association rules found.")
else:
    print("\nAssociation Rules:\n")
    print(rules[['antecedents', 'consequents', 'support', 'confidence', 'lift']])

# Save rules
rules.to_csv("market_basket_rules.csv", index=False)

print("\n Market Basket Analysis Completed!")