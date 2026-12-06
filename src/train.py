
import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split

from src.preprocessing import load_and_preprocess_data


# Create output folders
os.makedirs("models", exist_ok=True)
os.makedirs("outputs", exist_ok=True)


# Load preprocessed data
print("Loading preprocessed dataset...")

x_train, y_train, x_test, y_test = load_and_preprocess_data()


# Split training data into training and validation sets
x_train, x_val, y_train, y_val = train_test_split(
    x_train,
    y_train,
    test_size=0.1,
    random_state=42,
    stratify=y_train
)

print("\nTraining samples:", len(x_train))
print("Validation samples:", len(x_val))
print("Testing samples:", len(x_test))


# Create MLP classifier
model = MLPClassifier(
    hidden_layer_sizes=(128, 64),
    activation="relu",
    solver="adam",
    learning_rate_init=0.001,
    batch_size=256,
    max_iter=1,
    random_state=42
)


# Store training history
loss_history = []
accuracy_history = []

epochs = 10

print("\nStarting model training...\n")

for epoch in range(epochs):

    if epoch == 0:
        model.partial_fit(
            x_train,
            y_train,
            classes=np.arange(10)
        )
    else:
        model.partial_fit(x_train, y_train)

    loss = model.loss_
    accuracy = model.score(x_val, y_val)

    loss_history.append(loss)
    accuracy_history.append(accuracy)

    print(
        f"Epoch {epoch + 1}/{epochs} "
        f"- Loss: {loss:.4f} "
        f"- Validation Accuracy: {accuracy * 100:.2f}%"
    )


# Save trained model
joblib.dump(model, "models/image_classifier.joblib")

print("\nModel saved successfully!")


# Save training history
history = pd.DataFrame({
    "Epoch": range(1, epochs + 1),
    "Loss": loss_history,
    "Validation Accuracy": accuracy_history
})

history.to_csv("outputs/training_history.csv", index=False)


# Plot training curves
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.plot(range(1, epochs + 1), loss_history, marker="o")
plt.title("Training Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.grid(True)

plt.subplot(1, 2, 2)
plt.plot(
    range(1, epochs + 1),
    accuracy_history,
    marker="o"
)
plt.title("Validation Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.grid(True)

plt.tight_layout()

plt.savefig("outputs/training_curves.png")
plt.show()

print("\nTraining curves saved successfully!")
print("Training completed!")
