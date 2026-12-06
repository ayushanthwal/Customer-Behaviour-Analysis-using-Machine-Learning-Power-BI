import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

# -------------------------------
# 1. Load Scaled Dataset
# -------------------------------
df = pd.read_csv("retail_clean_scaled.csv")

# -------------------------------
# 2. Select Features
# -------------------------------
X = df[['Annual_Income', 'Spending_Score']]

# -------------------------------
# 3. Find Optimal Clusters (Elbow Method)
# -------------------------------
wcss = []

for i in range(1, 11):
    kmeans = KMeans(n_clusters=i, random_state=42)
    kmeans.fit(X)
    wcss.append(kmeans.inertia_)

# Plot Elbow Graph
plt.plot(range(1, 11), wcss)
plt.title("Elbow Method")
plt.xlabel("Number of Clusters")
plt.ylabel("WCSS")
plt.show()

# -------------------------------
# 4. Apply K-Means
# -------------------------------
kmeans = KMeans(n_clusters=4, random_state=42)
df['Cluster'] = kmeans.fit_predict(X)

# -------------------------------
# 5. Visualization
# -------------------------------
plt.scatter(df['Annual_Income'], df['Spending_Score'], c=df['Cluster'])
plt.xlabel("Annual Income")
plt.ylabel("Spending Score")
plt.title("Customer Segments")
plt.show()

# -------------------------------
# 6. Save Output
# -------------------------------
df.to_csv("clustered_data.csv", index=False)

print(" Clustering Completed!")