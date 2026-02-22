import torch.nn as nn


class AutoEncoder(nn.Module):
    def __init__(self, latent_dim=32, hidden_dim=256, hidden_dim1=128):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(784, hidden_dim),         nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim1), nn.ReLU(),
            nn.Linear(hidden_dim1, latent_dim), nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim1),
            nn.Linear(hidden_dim1, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, 784),         nn.Sigmoid(),
        )

    def forward(self, x):
        return self.decoder(self.encoder(x))
