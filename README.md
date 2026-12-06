
# Fashion-MNIST Image Classification

## 1. Project Overview

This project implements an image classification system using
Machine Learning and a Multi-Layer Perceptron (MLP) neural
network.

The system classifies clothing images into 10 categories
using the Fashion-MNIST dataset.

## 2. Objectives

- Load and preprocess image datasets.
- Normalize pixel values.
- Train an image classification model.
- Evaluate model performance.
- Display sample predictions with confidence scores.

## 3. Technologies Used

- Python
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- TensorFlow / Keras
- Streamlit

## 4. Dataset

Dataset: Fashion-MNIST

- Training images: 60,000
- Testing images: 10,000
- Image dimensions: 28 x 28 pixels
- Number of classes: 10
- Image format: Grayscale

### Classes

1. T-shirt/top
2. Trouser
3. Pullover
4. Dress
5. Coat
6. Sandal
7. Shirt
8. Sneaker
9. Bag
10. Ankle boot

## 5. Data Preprocessing

- Loaded the Fashion-MNIST dataset.
- Normalized pixel values from 0-255 to 0-1.
- Flattened each 28 x 28 image into 784 features.
- Split training data into training and validation sets.
- Kept the test dataset separate for final evaluation.

## 6. Model Architecture

Algorithm: Multi-Layer Perceptron (MLP)

Hidden layers: 128 and 64 neurons

Activation function: ReLU

Optimizer: Adam

Learning rate: 0.001

Batch size: 256

Epochs: 10

Output classes: 10

## 7. Model Evaluation

The model is evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix

Refer to the outputs folder for the generated evaluation
results and training curves.

## 8. Prediction Demo

The project includes a Streamlit application.

Features:
- Displays sample test images.
- Shows predicted class labels.
- Shows actual class labels.
- Displays prediction confidence.
- Shows correct and incorrect predictions.

## 9. How to Run

Install dependencies:

pip install -r requirements.txt

Run the training script:

python -m src.train

Run evaluation:

python -m src.evaluate

Launch the application:

streamlit run app.py

## 10. Project Outcome

A locally executable image classification system that
classifies Fashion-MNIST clothing images and displays
prediction results through an interactive Streamlit interface.
