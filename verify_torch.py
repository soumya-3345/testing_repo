
import sys
import platform
import torch

print("Python executable:", sys.executable)
print("Architecture:", platform.machine())
print("PyTorch version:", torch.__version__)

# Test 1: Tensor operations
a = torch.tensor([1.0, 2.0, 3.0])
b = a * 2

print("\nTensor operation:")
print(b)

# Test 2: Automatic differentiation
x = torch.tensor(2.0, requires_grad=True)
y = x**3 + 2*x

y.backward()

print("\nAutograd test:")
print("Function value:", y.item())
print("Calculated gradient:", x.grad.item())
print("Expected gradient:", 3 * (2**2) + 2)

# Test 3: Check Apple GPU support
print("\nMPS available:", torch.backends.mps.is_available())

if torch.backends.mps.is_available():
    device = torch.device("mps")
    z = torch.ones(3, device=device)
    print("MPS tensor:", z)
else:
    print("MPS unavailable; CPU can still run this project.")
