import torch
import torch.nn as nn

class HaploBlockModel(nn.Module):
    def __init__(self, H, d, embed_dim=16, hidden_dim=32):
        super().__init__()

        self.embedding = nn.Linear(d, embed_dim)

        self.U = nn.Parameter(torch.randn(H, embed_dim) * 0.01)

        self.alpha_net = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )

        self.beta0 = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        x_embed = self.embedding(x)

        block_scores = (x_embed * self.U).sum(dim=2)

        alpha = self.alpha_net(x_embed).squeeze(-1)
        alpha = torch.softmax(alpha, dim=1)

        y_pred = self.beta0 + (alpha * block_scores).sum(dim=1)

        return y_pred
