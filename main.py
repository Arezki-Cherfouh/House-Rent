import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error

# Scikit-learn models
from sklearn.ensemble import RandomForestRegressor  # model = RandomForestRegressor()
from sklearn.linear_model import LinearRegression   # model = LinearRegression()
from sklearn.svm import SVR                          # model = SVR(kernel='rbf')
from sklearn.tree import DecisionTreeRegressor       # model = DecisionTreeRegressor()
from sklearn.ensemble import GradientBoostingRegressor  # model = GradientBoostingRegressor()

# PyTorch
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

# TensorFlow
import tensorflow as tf
from tensorflow import keras

# ============================================================================
# 1. LOAD AND PREPARE DATA
# ============================================================================
print("Loading data...")
df = pd.read_csv('real_estate_dataset.csv')

# Separate features and target
X = df.drop(['ID', 'Price'], axis=1)
y = df['Price']

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print(f"Training samples: {len(X_train)}, Test samples: {len(X_test)}")
print(f"Number of features: {X_train.shape[1]}\n")

# ============================================================================
# 2. SCIKIT-LEARN MODEL
# ============================================================================
print("=" * 60)
print("SCIKIT-LEARN MODEL")
print("=" * 60)

# Choose your model here (uncomment one):
model = RandomForestRegressor(n_estimators=100, random_state=42)  # Current model
# model = LinearRegression()
# model = SVR(kernel='rbf', C=100, gamma=0.1)
# model = DecisionTreeRegressor(random_state=42)
# model = GradientBoostingRegressor(n_estimators=100, random_state=42)

# Train
print(f"Training {model.__class__.__name__}...")
model.fit(X_train_scaled, y_train)

# Predict
y_pred_sklearn = model.predict(X_test_scaled)

# Evaluate
mse_sklearn = mean_squared_error(y_test, y_pred_sklearn)
rmse_sklearn = np.sqrt(mse_sklearn)
mae_sklearn = mean_absolute_error(y_test, y_pred_sklearn)
r2_sklearn = r2_score(y_test, y_pred_sklearn)

print(f"RMSE: ${rmse_sklearn:,.2f}")
print(f"MAE: ${mae_sklearn:,.2f}")
print(f"R² Score: {r2_sklearn:.4f}\n")

# ============================================================================
# 3. PYTORCH MODEL
# ============================================================================
print("=" * 60)
print("PYTORCH MODEL")
print("=" * 60)

# Dataset class
class RealEstateDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.FloatTensor(X)
        self.y = torch.FloatTensor(y.values)
    
    def __len__(self):
        return len(self.X)
    
    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

# Neural network
class NeuralNet(nn.Module):
    def __init__(self, input_size):
        super(NeuralNet, self).__init__()
        self.fc1 = nn.Linear(input_size, 64)
        self.fc2 = nn.Linear(64, 32)
        self.fc3 = nn.Linear(32, 16)
        self.fc4 = nn.Linear(16, 1)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.2)
    
    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.relu(self.fc2(x))
        x = self.dropout(x)
        x = self.relu(self.fc3(x))
        x = self.fc4(x)
        return x

# Prepare data
train_dataset = RealEstateDataset(X_train_scaled, y_train)
test_dataset = RealEstateDataset(X_test_scaled, y_test)
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

# Create model
input_size = X_train.shape[1]
pytorch_model = NeuralNet(input_size)
criterion = nn.MSELoss()
optimizer = optim.Adam(pytorch_model.parameters(), lr=0.001)

# Train
print("Training PyTorch model...")
epochs = 100
for epoch in range(epochs):
    pytorch_model.train()
    for X_batch, y_batch in train_loader:
        optimizer.zero_grad()
        outputs = pytorch_model(X_batch)
        loss = criterion(outputs.squeeze(), y_batch)
        loss.backward()
        optimizer.step()
    
    if (epoch + 1) % 20 == 0:
        print(f"Epoch [{epoch+1}/{epochs}], Loss: {loss.item():.4f}")

# Predict
pytorch_model.eval()
with torch.no_grad():
    y_pred_pytorch = []
    for X_batch, _ in test_loader:
        outputs = pytorch_model(X_batch)
        y_pred_pytorch.extend(outputs.squeeze().numpy())
    y_pred_pytorch = np.array(y_pred_pytorch)

# Evaluate
mse_pytorch = mean_squared_error(y_test, y_pred_pytorch)
rmse_pytorch = np.sqrt(mse_pytorch)
mae_pytorch = mean_absolute_error(y_test, y_pred_pytorch)
r2_pytorch = r2_score(y_test, y_pred_pytorch)

print(f"\nRMSE: ${rmse_pytorch:,.2f}")
print(f"MAE: ${mae_pytorch:,.2f}")
print(f"R² Score: {r2_pytorch:.4f}\n")

# ============================================================================
# 4. TENSORFLOW MODEL
# ============================================================================
print("=" * 60)
print("TENSORFLOW MODEL")
print("=" * 60)

# Create model
tf_model = keras.Sequential([
    keras.layers.Dense(64, activation='relu', input_shape=(input_size,)),
    keras.layers.Dropout(0.2),
    keras.layers.Dense(32, activation='relu'),
    keras.layers.Dropout(0.2),
    keras.layers.Dense(16, activation='relu'),
    keras.layers.Dense(1)
])

# Compile
tf_model.compile(
    optimizer='adam',
    loss='mse',
    metrics=['mae']
)

# Train
print("Training TensorFlow model...")
history = tf_model.fit(
    X_train_scaled, y_train,
    epochs=100,
    batch_size=32,
    validation_split=0.2,
    verbose=0
)

print(f"Final training loss: {history.history['loss'][-1]:.4f}")
print(f"Final validation loss: {history.history['val_loss'][-1]:.4f}")

# Predict
y_pred_tf = tf_model.predict(X_test_scaled, verbose=0).squeeze()

# Evaluate
mse_tf = mean_squared_error(y_test, y_pred_tf)
rmse_tf = np.sqrt(mse_tf)
mae_tf = mean_absolute_error(y_test, y_pred_tf)
r2_tf = r2_score(y_test, y_pred_tf)

print(f"\nRMSE: ${rmse_tf:,.2f}")
print(f"MAE: ${mae_tf:,.2f}")
print(f"R² Score: {r2_tf:.4f}\n")

# ============================================================================
# 5. COMPARISON
# ============================================================================
print("=" * 60)
print("MODEL COMPARISON")
print("=" * 60)

results = pd.DataFrame({
    'Model': ['Scikit-learn', 'PyTorch', 'TensorFlow'],
    'RMSE': [rmse_sklearn, rmse_pytorch, rmse_tf],
    'MAE': [mae_sklearn, mae_pytorch, mae_tf],
    'R² Score': [r2_sklearn, r2_pytorch, r2_tf]
})

print(results.to_string(index=False))
print("\nBest model (by RMSE):", results.loc[results['RMSE'].idxmin(), 'Model'])
print("Best model (by R²):", results.loc[results['R² Score'].idxmax(), 'Model'])