import pandas as pd
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.cluster import AgglomerativeClustering

# -------------------------------
# 1. Load Dataset
# -------------------------------
df = pd.read_csv("retail_clean_scaled.csv")

# -------------------------------
# 2. Select Features
# -------------------------------
X = df[['Annual_Income', 'Spending_Score']]

# -------------------------------
# 3. Dendrogram (IMPORTANT)
# -------------------------------
linked = linkage(X, method='ward')

plt.figure(figsize=(10,5))
dendrogram(linked)
plt.title("Dendrogram")
plt.xlabel("Customers")
plt.ylabel("Distance")
plt.show()

# -------------------------------
# 4. Apply Hierarchical Clustering
# -------------------------------
hc = AgglomerativeClustering(n_clusters=4)
df['HC_Cluster'] = hc.fit_predict(X)

# -------------------------------
# 5. Visualization
# -------------------------------
plt.scatter(df['Annual_Income'], df['Spending_Score'], c=df['HC_Cluster'])
plt.xlabel("Annual Income")
plt.ylabel("Spending Score")
plt.title("Hierarchical Clustering")
plt.show()

# -------------------------------
# 6. Save Output
# -------------------------------
df.to_csv("hierarchical_clustered.csv", index=False)

print(" Hierarchical Clustering Completed!")