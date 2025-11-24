import torch
from sympy.simplify.simplify import sum_add, sum_combine

import train_addition
import train_wine


# https://www.youtube.com/watch?v=8l_aDqLRrVg

def print_gpu_info():
    if torch.cuda.is_available():
        # Get the index of the currently selected CUDA device
        gpu_id = torch.cuda.current_device()
        print(f"PyTorch is currently using GPU with ID: {gpu_id}")

        # You can also get the name of the GPU
        gpu_name = torch.cuda.get_device_name(gpu_id)
        print(f"GPU Name: {gpu_name}")
    else:
        print("No GPU available. PyTorch is using the CPU.")


def addition_example():
    # Train
    model = train_addition.train_model()

    # Optionally save and load to show full workflw
    torch.save(model.state_dict(), "sum_model.pth")

    # Load model (as you would in a separate script)
    loaded_model = train_addition.SumModel()
    loaded_model.load_state_dict(torch.load("sum_model.pth"))

    # Use the loaded model
    train_addition.use_model(loaded_model)


def play_with_torch():
    a = torch.tensor([[1.0,2.0],[3.0,4.0]])
    b = torch.tensor([[5.0, 6.0], [7.0, 8.0]])
    c = a @ b
    print(f'a @ b = {c}')
    print(f'a.mean(0) = {a.mean(0)}')

def test_grad():
    x = torch.tensor(3.0, requires_grad=True)
    y = x**2
    y.backward()
    print(x.grad)

def find_minimum():
    x = torch.randn(1, requires_grad=True)
    alpha = 0.01

    for _ in range(1000):
        f = x**2 + 2*x + 1
        f.backward()

        with torch.no_grad():
            x -= alpha * x.grad
            x.grad.zero_()

    print(f'Minimum found at x = {x.item():.3f}, f(x) = {f.item():.3f}')

if __name__ == "__main__":
    print_gpu_info()
    train_wine.train()
    # find_minimum()
    # test_grad()
    # play_with_torch()
    # addition_example()

