# Program 1: Train SVM and KNN Models
import numpy as np
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
# Load the Iris dataset
iris = load_iris()
# Create DataFrame
df = pd.DataFrame(iris.data, columns=iris.feature_names)
df["target"] = iris.target
# Separate features and target
X = df.drop("target", axis=1)
y = df["target"]
# Split dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
# Scale the features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
# Train SVM model
svm_model = SVC(kernel="rbf", C=1.0)
svm_model.fit(X_train_scaled, y_train)
# Train KNN model
knn_model = KNeighborsClassifier(n_neighbors=5)
knn_model.fit(X_train_scaled, y_train)
# Make predictions
svm_predictions = svm_model.predict(X_test_scaled)
knn_predictions = knn_model.predict(X_test_scaled)
# Calculate accuracy
svm_accuracy = accuracy_score(y_test, svm_predictions)
knn_accuracy = accuracy_score(y_test, knn_predictions)
# Display results
print("SVM Accuracy:", round(svm_accuracy * 100, 2), "%")
print("KNN Accuracy:", round(knn_accuracy * 100, 2), "%")
print("\nSVM Predictions:")
print(svm_predictions)
print("\nKNN Predictions:")
print(knn_predictions)
