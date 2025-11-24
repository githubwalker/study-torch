import torch

# https://www.youtube.com/watch?v=8l_aDqLRrVg

def relu(x):
    return torch.maximum(x, torch.zeros_like(x))


def train_wine(wine) -> type[torch.Tensor, torch.Tensor]:
    assert(wine.shape[1] == 12)
    print(f'wine shape[0] = {wine.shape[0]}')
    print(f'wine shape[1] = {wine.shape[1]}')
    Y = wine[:, 11].unsqueeze(1)
    X = wine[:, :-1]

    # Нормализация данных (критически важно для сходимости!)
    # Вычитаем среднее и делим на стандартное отклонение для каждого признака
    X = (X - X.mean(dim=0)) / X.std(dim=0)

    W = torch.randn(X.shape[1], 1, requires_grad=True)
    b = torch.randn(1, requires_grad=True)

    alpha = 0.01

    for _ in range(1000):
        y_train = X @ W + b
        loss = ((y_train - Y) **2).mean()
        loss.backward()
        with torch.no_grad():
            W -= alpha * W.grad
            b -= alpha * b.grad

        W.grad = None
        b.grad = None
        # print(f'loss = {loss}')

    return [W, b]

def check_model(model: type[torch.Tensor, torch.Tensor], wine_check: torch.Tensor):
    W, b = model

    Y = wine_check[:, 11].unsqueeze(1)
    X = wine_check[:, :-1]
    X = (X - X.mean(dim=0)) / X.std(dim=0)

    y_model = X @ W + b
    loss = ((y_model - Y) ** 2).mean()
    print(f'check loss = {loss}')
    # print(f'y_model = {y_model}')

def train_and_check(file_name: str) -> type[torch.Tensor, torch.Tensor]:
    wine = torch.load(file_name)
    train_size = int(wine.shape[0] * 0.6)

    check_size = wine.shape[0] - train_size

    model = train_wine(wine[:train_size,])
    check_model(model, wine[train_size:,])
    return model


def train():
    train_and_check("./train-files/wine-red.pt")
    train_and_check("./train-files/wine-white.pt")


