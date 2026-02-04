This project compares multiple machine learning and deep learning approaches for predicting real estate prices. It uses a single dataset and evaluates classical ML models alongside neural networks implemented in PyTorch and TensorFlow to understand performance differences.

What the project does:

Loads and preprocesses a real estate dataset
Scales numerical features
Trains and evaluates a Scikit-learn regression model
Builds and trains a custom neural network using PyTorch
Builds and trains a neural network using TensorFlow/Keras
Compares models using RMSE, MAE, and R² metrics

Models included:

Random Forest Regressor (default)
Linear Regression
Support Vector Regressor
Decision Tree Regressor
Gradient Boosting Regressor
Fully connected neural networks in PyTorch
Fully connected neural networks in TensorFlow

Dataset requirements:
The dataset must be a CSV file named real_estate_dataset.csv and include:

An ID column
A Price column as the target
All remaining columns as numerical features

How to run:

1. Install dependencies: pandas, numpy, scikit-learn, torch, tensorflow
2. Place the dataset file in the project directory
3. Run the Python script
4. Review printed metrics and model comparison results

Output:
The script prints evaluation metrics for each model and identifies the best-performing model based on RMSE and R² score.

Purpose:
This project is intended for learning, benchmarking, and comparing ML vs DL approaches on tabular regression problems.
