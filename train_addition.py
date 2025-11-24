import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader


# 1. Dataset: pairs (A, B) with label A + B
class SumDataset(Dataset):
    def __init__(self, num_samples=10000):
        # Random integers in [0, 100)
        self.a = torch.randint(0, 100, (num_samples, 1), dtype=torch.float32)
        self.b = torch.randint(0, 100, (num_samples, 1), dtype=torch.float32)
        self.x = torch.cat([self.a, self.b], dim=1)          # shape: [N, 2]
        self.y = (self.a + self.b)                           # shape: [N, 1]

    def __len__(self):
        return len(self.x)

    def __getitem__(self, idx):
        return self.x[idx], self.y[idx]


# 2. Simple regression model: f([A, B]) ≈ A + B
class SumModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2, 16),
            nn.ReLU(),
            nn.Linear(16, 1),
        )

    def forward(self, x):
        return self.net(x)


def train_model():
    # Hyperparameters
    batch_size = 64
    lr = 1e-3
    epochs = 15

    # Data
    dataset = SumDataset(num_samples=10000)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    # Model, loss, optimizer
    model = SumModel()
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    # Training loop
    model.train()
    for epoch in range(epochs):
        total_loss = 0.0
        for x_batch, y_batch in loader:
            pred = model(x_batch)
            loss = criterion(pred, y_batch)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        avg_loss = total_loss / len(loader)
        print(f"Epoch [{epoch+1}/{epochs}] - Loss: {avg_loss:.6f}")

    return model

def use_model(model: SumModel):
    model.eval()
    with torch.no_grad():
        # Example inputs
        test_inputs = torch.tensor([[3.0, 5.0],
                                    [10.0, 7.0],
                                    [42.0, 58.0]])
        preds = model(test_inputs).squeeze(1)  # shape: [3]
        for inp, pred in zip(test_inputs, preds):
            a, b = inp.tolist()
            print(f"{a} + {b} ≈ {pred.item():.2f}")
