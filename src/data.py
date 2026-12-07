
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split


def generate_dataset(n_samples=1000, noise_std=0.1, seed=42):
    # Generate reproducible random data
    rng = np.random.default_rng(seed)

    x = rng.uniform(-np.pi, np.pi, size=(n_samples, 1))
    noise = rng.normal(
        loc=0.0,
        scale=noise_std,
        size=(n_samples, 1)
    )

    y = np.sin(x) + noise

    # 70% training, 30% temporary set
    x_train, x_temp, y_train, y_temp = train_test_split(
        x, y,
        test_size=0.30,
        random_state=seed
    )

    # Split the remaining 30% equally
    x_val, x_test, y_val, y_test = train_test_split(
        x_temp, y_temp,
        test_size=0.50,
        random_state=seed
    )

    return x_train, y_train, x_val, y_val, x_test, y_test


if __name__ == "__main__":
    x_train, y_train, x_val, y_val, x_test, y_test = (
        generate_dataset()
    )

    print("Training:", x_train.shape, y_train.shape)
    print("Validation:", x_val.shape, y_val.shape)
    print("Test:", x_test.shape, y_test.shape)

    # Smooth ground-truth curve for visualization
    x_true = np.linspace(-np.pi, np.pi, 500).reshape(-1, 1)
    y_true = np.sin(x_true)

    plt.figure(figsize=(10, 6))

    plt.plot(
        x_true.ravel(), y_true.ravel(),
        label="True function: sin(x)",
        color="black"
    )

    plt.scatter(
        x_train.ravel(), y_train.ravel(),
        s=18, alpha=0.6, label="Training"
    )
    plt.scatter(
        x_val.ravel(), y_val.ravel(),
        s=22, alpha=0.7, label="Validation"
    )
    plt.scatter(
        x_test.ravel(), y_test.ravel(),
        s=22, alpha=0.7, label="Test"
    )

    plt.xlabel("x")
    plt.ylabel("y")
    plt.title("Function Learning Lab: Synthetic Dataset")
    plt.legend()
    plt.grid(alpha=0.2)
    plt.tight_layout()
    plt.show()
