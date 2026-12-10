
# NeuroDigit AI

## Overview
NeuroDigit is a handwritten digit recognition application built using a neural network implemented from scratch with NumPy.

## Features
- Handwritten digit recognition (0-9)
- Interactive drawing canvas
- Image upload
- Prediction confidence
- Probability distribution visualization

## Neural Network Architecture
- Input Layer: 784 neurons
- Hidden Layer: 128 neurons
- Output Layer: 10 neurons
- ReLU Activation
- Softmax Activation
- Cross-Entropy Loss
- Backpropagation
- Gradient Descent

## Technology Stack
- Python
- NumPy
- Streamlit
- Matplotlib
- Pandas
- Pillow

## Run Locally

Install dependencies:

pip install -r requirements.txt

Start application:

streamlit run app.py

## Model Training

Run:

python train.py

The trained model is saved in models/mnist_model.npz.

## Model Performance

- Dataset: MNIST
- Training samples: 60,000
- Testing samples: 10,000
- Test Accuracy: 95.85%D:\AI intern projects\01_Neural_Network