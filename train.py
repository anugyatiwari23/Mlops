# src/train.py
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import mlflow
import mlflow.sklearn

# Load data
iris = load_iris()
X_train, X_test, y_train, y_test = train_test_split(
    iris.data, iris.target, test_size=0.2, random_state=42
)

# Train model with MLflow tracking
with mlflow.start_run():
    # 1. Train the model
    model = RandomForestClassifier(n_estimators=100)
    model.fit(X_train, y_train)

    # 2. Make predictions
    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)

    # 3. Log metrics and model to Azure/MLflow
    mlflow.log_param('n_estimators', 100)
    mlflow.log_metric('accuracy', accuracy)
    mlflow.sklearn.log_model(model, 'model')

    print(f'Accuracy: {accuracy}')