import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# -------------------------------
# 1. Load Dataset
# -------------------------------
df = pd.read_csv("retail_clean_scaled.csv")

# -------------------------------
# 2. Create Target Variable
# -------------------------------
# High spender = 1 if spending score > 0 (since scaled)
df['Target'] = df['Spending_Score'].apply(lambda x: 1 if x > 0 else 0)

# -------------------------------
# 3. Select Features
# -------------------------------
X = df[['Age', 'Annual_Income', 'Purchase_Amount', 'Quantity']]
y = df['Target']

# -------------------------------
# 4. Train-Test Split
# -------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -------------------------------
# 5. Logistic Regression
# -------------------------------
lr = LogisticRegression()
lr.fit(X_train, y_train)
y_pred_lr = lr.predict(X_test)

print("\nLogistic Regression Accuracy:", accuracy_score(y_test, y_pred_lr))

# -------------------------------
# 6. Decision Tree
# -------------------------------
dt = DecisionTreeClassifier()
dt.fit(X_train, y_train)
y_pred_dt = dt.predict(X_test)

print("\nDecision Tree Accuracy:", accuracy_score(y_test, y_pred_dt))

# -------------------------------
# 7. Random Forest
# -------------------------------
rf = RandomForestClassifier()
rf.fit(X_train, y_train)
y_pred_rf = rf.predict(X_test)

print("\nRandom Forest Accuracy:", accuracy_score(y_test, y_pred_rf))

# -------------------------------
# 8. Detailed Report (Best Model)
# -------------------------------
print("\nClassification Report (Random Forest):\n")
print(classification_report(y_test, y_pred_rf))

print("\n Classification Completed!")