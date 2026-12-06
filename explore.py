
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.datasets import fashion_mnist

# Load Fashion-MNIST dataset
print("Loading Fashion-MNIST dataset...")

(x_train, y_train), (x_test, y_test) = fashion_mnist.load_data()

# Class names
class_names = [
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"
]

# Display dataset information
print("\nDataset Information")
print("-------------------")
print("Training images:", x_train.shape)
print("Training labels:", y_train.shape)
print("Testing images:", x_test.shape)
print("Testing labels:", y_test.shape)

print("\nNumber of classes:", len(class_names))
print("Image dimensions:", x_train.shape[1:])

# Display sample images
plt.figure(figsize=(10, 5))

for i in range(10):
    plt.subplot(2, 5, i + 1)
    plt.imshow(x_train[i], cmap="gray")
    plt.title(class_names[y_train[i]])
    plt.axis("off")

plt.tight_layout()
plt.savefig("outputs/sample_images.png")
plt.show()

# Save dataset
np.savez_compressed(
    "dataset/fashion_mnist.npz",
    x_train=x_train,
    y_train=y_train,
    x_test=x_test,
    y_test=y_test
)

print("\nDataset saved successfully!")
