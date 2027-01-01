# Program 3: Compare SVM and KNN with Different Parameters
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
# Load Iris dataset
iris = load_iris()
X = iris.data
y = iris.target
# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
# Scale features
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)
# Store results
results = []
# Test different SVM C values
for c_value in [0.1, 1, 10, 100]:

    model = SVC(kernel="rbf", C=c_value)

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    results.append({
        "Model": "SVM",
        "Parameter": c_value,
        "Accuracy": accuracy
    })
# Test different KNN neighbor values
for k in [1, 3, 5, 7, 9]:

    model = KNeighborsClassifier(n_neighbors=k)

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    results.append({
        "Model": "KNN",
        "Parameter": k,
        "Accuracy": accuracy
    })
# Create results DataFrame
results_df = pd.DataFrame(results)
print("\nModel Performance Comparison:")
print(results_df.to_string(index=False))
# Plot model performance
plt.figure(figsize=(10, 5))
for model_name in results_df["Model"].unique():

    model_data = results_df[
        results_df["Model"] == model_name
    ]

    plt.plot(
        model_data["Parameter"],
        model_data["Accuracy"],
        marker="o",
        label=model_name
    )

plt.title("SVM vs KNN Performance Comparison")
plt.xlabel("Parameter Value (C for SVM, K for KNN)")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(True)

plt.show()
# Explain when to use each model
print("\nWhen to Use What?")

print("""
SVM:
1. Suitable for high-dimensional datasets.
2. Effective when there is a clear separation between classes.
3. Useful for complex classification problems with kernel functions.
KNN:
1. Suitable for smaller datasets.
2. Easy to understand and implement.
3. Useful when nearby data points have similar labels.
Conclusion:
SVM is useful for complex classification tasks,
while KNN is useful for simple, distance-based classification.
The best model depends on dataset size, structure and performance.
""")
