"""PyTorch cancellation challenger."""

from torch import nn


class CancelMLP(nn.Module):
    """Map preprocessed order features to one cancellation logit per row."""

    def __init__(self, width):
        """Initialize the hidden layers and output head for the given feature width.

        Args:
            width (int): Number of preprocessed features per order.
        """
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(width, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )
        for layer in self.layers:
            if isinstance(layer, nn.Linear):
                nn.init.kaiming_normal_(layer.weight)
                nn.init.zeros_(layer.bias)

    def forward(self, features):
        """Accept a batch of shape (orders, width) and return an (orders,) tensor.

        Args:
            features (torch.Tensor): Batch with shape (orders, width).
        """
        return self.layers(features).squeeze(-1)
