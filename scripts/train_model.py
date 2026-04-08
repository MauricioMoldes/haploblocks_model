import torch
from torch.utils.data import DataLoader
import numpy as np

from haplomodel.model import HaploBlockModel
from haplomodel.dataset import HaploDataset
from haplomodel.train import train
from haplomodel.config import CONFIG

def main():
    # dummy data (replace with real data)
    N, H, d = 100, 10, 64
    X = np.random.rand(N, H, d)
    y = np.random.rand(N)

    dataset = HaploDataset(X, y)
    dataloader = DataLoader(dataset, batch_size=CONFIG["batch_size"], shuffle=True)

    model = HaploBlockModel(H, d)

    optimizer = torch.optim.Adam(model.parameters(), lr=CONFIG["learning_rate"])
    loss_fn = torch.nn.MSELoss()

    for epoch in range(CONFIG["epochs"]):
        train(model, dataloader, optimizer, loss_fn)
        print(f"Epoch {epoch+1} done")

if __name__ == "__main__":
    main()
