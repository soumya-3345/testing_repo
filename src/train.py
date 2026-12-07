
import numpy as np
import matplotlib.pyplot as plt
import torch
from torch import nn

from data import generate_dataset
from model import FunctionApproximator


# 1. Reproducibility
torch.manual_seed(42)

# 2. Generate the dataset
x_train, y_train, x_val, y_val, x_test, y_test = (
    generate_dataset()
)

# 3. Convert NumPy arrays into PyTorch tensors
x_train = torch.tensor(x_train, dtype=torch.float32)
y_train = torch.tensor(y_train, dtype=torch.float32)

x_val = torch.tensor(x_val, dtype=torch.float32)
y_val = torch.tensor(y_val, dtype=torch.float32)

x_test = torch.tensor(x_test, dtype=torch.float32)
y_test = torch.tensor(y_test, dtype=torch.float32)

# 4. Initialize the model, loss and optimizer
model = FunctionApproximator(hidden_units=32)

criterion = nn.MSELoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.01
)

# 5. Training configuration
epochs = 1000

train_losses = []
val_losses = []

# 6. Training loop
for epoch in range(epochs):

    # Training mode
    model.train()

    # Clear gradients from the previous update
    optimizer.zero_grad()

    # Forward pass
    predictions = model(x_train)

    # Calculate training loss
    loss = criterion(predictions, y_train)

    # Calculate gradients
    loss.backward()

    # Update weights and biases
    optimizer.step()

    # Record training loss
    train_losses.append(loss.item())

    # 7. Evaluate on validation data
    model.eval()

    with torch.no_grad():
        val_predictions = model(x_val)
        val_loss = criterion(val_predictions, y_val)

    val_losses.append(val_loss.item())

    # Print progress occasionally
    if (epoch + 1) % 100 == 0:
        print(
            f"Epoch {epoch + 1:4d} | "
            f"Train Loss: {loss.item():.6f} | "
            f"Val Loss: {val_loss.item():.6f}"
        )

# 8. Plot training and validation loss
plt.figure(figsize=(10, 5))

plt.plot(train_losses, label="Training loss")
plt.plot(val_losses, label="Validation loss")

plt.xlabel("Epoch")
plt.ylabel("MSE loss")
plt.title("Training Progress")
plt.legend()
plt.grid(alpha=0.2)
plt.tight_layout()
plt.show()

# 9. Plot the learned function
x_grid = np.linspace(-np.pi, np.pi, 500).reshape(-1, 1)
x_grid_tensor = torch.tensor(x_grid, dtype=torch.float32)

model.eval()

with torch.no_grad():
    y_pred = model(x_grid_tensor).numpy()

plt.figure(figsize=(10, 5))

plt.plot(x_grid, np.sin(x_grid), label="True sin(x)")
plt.plot(x_grid, y_pred, label="ANN prediction")
plt.scatter(
    x_train.numpy(),
    y_train.numpy(),
    s=10,
    alpha=0.3,
    label="Training observations"
)

plt.xlabel("x")
plt.ylabel("y")
plt.title("Function Learning Lab: Learned Function")
plt.legend()
plt.grid(alpha=0.2)
plt.tight_layout()
plt.show()

print("\nTraining complete!")
