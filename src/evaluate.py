
import os
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

from src.preprocessing import load_and_preprocess_data


# Create output folder
os.makedirs("outputs", exist_ok=True)

# Class names
class_names = [
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot"
]


# Load test data
print("Loading test dataset...")

x_train, y_train, x_test, y_test = load_and_preprocess_data()


# Load trained model
print("\nLoading trained model...")

model = joblib.load("models/image_classifier.joblib")


# Make predictions
print("\nPredicting test images...")

y_pred = model.predict(x_test)


# Calculate accuracy
accuracy = accuracy_score(y_test, y_pred)

print("\nMODEL EVALUATION RESULTS")
print("------------------------")
print(f"Test Accuracy: {accuracy * 100:.2f}%")


# Classification report
report = classification_report(
    y_test,
    y_pred,
    target_names=class_names,
    output_dict=True
)

report_df = pd.DataFrame(report).transpose()

print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    target_names=class_names
))


# Save classification report
report_df.to_csv("outputs/classification_report.csv")


# Generate confusion matrix
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(12, 9))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=class_names,
    yticklabels=class_names
)

plt.title("Fashion-MNIST Confusion Matrix")
plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")
plt.xticks(rotation=45)
plt.yticks(rotation=0)
plt.tight_layout()

plt.savefig("outputs/confusion_matrix.png")
plt.show()


# Save accuracy
with open("outputs/model_accuracy.txt", "w") as file:
    file.write(f"Test Accuracy: {accuracy * 100:.2f}%")

print("\nEvaluation completed successfully!")
print("Confusion matrix saved!")
print("Classification report saved!")
