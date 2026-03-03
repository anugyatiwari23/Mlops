# src/train_viz.py
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, ConfusionMatrixDisplay
import mlflow
import mlflow.sklearn

# Load data
iris = load_iris()
X_train, X_test, y_train, y_test = train_test_split(
    iris.data, iris.target, test_size=0.2, random_state=42
)

# Train model with MLflow tracking [cite: 256, 257]
with mlflow.start_run():
    # 1. Train the model [cite: 258, 259]
    model = RandomForestClassifier(n_estimators=100)
    model.fit(X_train, y_train)

    # 2. Make predictions [cite: 260, 261]
    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)

    # 3. Create Visualization: Confusion Matrix
    fig, ax = plt.subplots(figsize=(6, 6))
    ConfusionMatrixDisplay.from_predictions(
        y_test, predictions, display_labels=iris.target_names, cmap='Blues', ax=ax
    )
    plt.title("Confusion Matrix for Iris Classification")
    
    # Save the plot as an image file
    plot_filename = "confusion_matrix.png"
    plt.savefig(plot_filename)
    
    # 4. Log metrics, model, AND the image to Azure/MLflow [cite: 262-264]
    mlflow.log_param('n_estimators', 100)
    mlflow.log_metric('accuracy', accuracy)
    mlflow.sklearn.log_model(model, 'model')
    
    # This specifically logs our graph into the MLOps tracking system [cite: 27]
    mlflow.log_artifact(plot_filename)

    print(f'Accuracy: {accuracy}')
    print(f'Successfully saved and logged visualization: {plot_filename}')