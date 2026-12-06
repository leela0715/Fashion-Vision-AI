
import numpy as np

def load_and_preprocess_data():

    # Load saved Fashion-MNIST dataset
    data = np.load("dataset/fashion_mnist.npz")

    x_train = data["x_train"]
    y_train = data["y_train"]

    x_test = data["x_test"]
    y_test = data["y_test"]

    # Normalize pixel values between 0 and 1
    x_train = x_train.astype("float32") / 255.0
    x_test = x_test.astype("float32") / 255.0

    # Flatten 28x28 images into 784 features
    x_train = x_train.reshape(x_train.shape[0], -1)
    x_test = x_test.reshape(x_test.shape[0], -1)

    print("Preprocessing completed successfully!")

    print("Training data shape:", x_train.shape)
    print("Testing data shape:", x_test.shape)

    print("Minimum pixel value:", x_train.min())
    print("Maximum pixel value:", x_train.max())

    return x_train, y_train, x_test, y_test


if __name__ == "__main__":
    load_and_preprocess_data()
