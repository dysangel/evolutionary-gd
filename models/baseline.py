"""
Baseline sequential MLP for comparison.

This is a standard end-to-end trained network that serves as our control.
"""
import torch
import torch.nn as nn


class BaselineMLP(nn.Module):
    """
    Standard sequential MLP trained with end-to-end backpropagation.

    Architecture matches the total capacity of experimental models
    for fair comparison.

    Args:
        input_dim: Input feature dimension (784 for MNIST)
        hidden_dim: Hidden layer dimension
        num_classes: Number of output classes
        num_layers: Number of hidden layers
    """

    def __init__(
        self,
        input_dim: int = 784,
        hidden_dim: int = 128,
        num_classes: int = 10,
        num_layers: int = 3,
    ):
        super().__init__()

        layers = []

        # First layer: input -> hidden
        layers.append(nn.Linear(input_dim, hidden_dim))
        layers.append(nn.ReLU())

        # Hidden layers
        for _ in range(num_layers - 1):
            layers.append(nn.Linear(hidden_dim, hidden_dim))
            layers.append(nn.ReLU())

        # Output layer
        layers.append(nn.Linear(hidden_dim, num_classes))

        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)

    def get_gradient_norm(self) -> float:
        """Compute the L2 norm of all gradients (for monitoring)."""
        total_norm = 0.0
        for p in self.parameters():
            if p.grad is not None:
                total_norm += p.grad.data.norm(2).item() ** 2
        return total_norm ** 0.5


class BaselineMLPDeep(nn.Module):
    """
    Deeper baseline to match the grid architecture's depth.

    This has more layers to account for the 2-row grid structure.
    """

    def __init__(
        self,
        input_dim: int = 784,
        hidden_dim: int = 128,
        num_classes: int = 10,
        num_layers: int = 6,  # Matches 2 rows x 3 blocks depth
    ):
        super().__init__()

        layers = []

        # First layer
        layers.append(nn.Linear(input_dim, hidden_dim))
        layers.append(nn.ReLU())

        # Hidden layers
        for _ in range(num_layers - 1):
            layers.append(nn.Linear(hidden_dim, hidden_dim))
            layers.append(nn.ReLU())

        # Output
        layers.append(nn.Linear(hidden_dim, num_classes))

        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)

    def get_gradient_norm(self) -> float:
        total_norm = 0.0
        for p in self.parameters():
            if p.grad is not None:
                total_norm += p.grad.data.norm(2).item() ** 2
        return total_norm ** 0.5
