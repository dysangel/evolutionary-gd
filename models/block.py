"""
Core trainable block with local classifier head.

This is the fundamental building block for our experiments.
Each block can train independently using only its local loss.
"""
import torch
import torch.nn as nn


class TrainableBlock(nn.Module):
    """
    A neural network block with its own local classifier head.

    The block processes input and can be trained using its local head,
    keeping gradients contained within the block.

    Args:
        input_dim: Size of input features
        hidden_dim: Size of hidden layer
        output_dim: Size of block output (for downstream use)
        num_classes: Number of classes for local head (default: 10 for MNIST)
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        output_dim: int,
        num_classes: int = 10,
    ):
        super().__init__()

        # Main processing layers
        self.main = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim),
        )

        # Local classifier head - used for local training signal
        self.local_head = nn.Linear(output_dim, num_classes)

        # Track whether this block is frozen
        self.frozen = False

    def forward(self, x: torch.Tensor, return_features: bool = False) -> torch.Tensor:
        """
        Forward pass through the block.

        Args:
            x: Input tensor of shape (batch, input_dim)
            return_features: If True, return (features, logits)
                           If False, return just features

        Returns:
            Features (and optionally local predictions)
        """
        features = self.main(x)

        if return_features:
            local_logits = self.local_head(features)
            return features, local_logits

        return features

    def get_local_loss(
        self,
        x: torch.Tensor,
        target: torch.Tensor,
        criterion: nn.Module = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Compute local loss for this block.

        This is the key method for independent training:
        - Forward pass through block
        - Compute loss via local head
        - Gradients stay within this block

        Args:
            x: Input tensor
            target: Target labels
            criterion: Loss function (default: CrossEntropyLoss)

        Returns:
            (loss, features) - loss for backprop, features for downstream use
        """
        if criterion is None:
            criterion = nn.CrossEntropyLoss()

        features, local_logits = self.forward(x, return_features=True)
        loss = criterion(local_logits, target)

        return loss, features

    def freeze(self):
        """Freeze this block's parameters."""
        for param in self.parameters():
            param.requires_grad = False
        self.frozen = True

    def unfreeze(self):
        """Unfreeze this block's parameters."""
        for param in self.parameters():
            param.requires_grad = True
        self.frozen = False

    def get_gradient_norm(self) -> float:
        """Compute the L2 norm of gradients (for monitoring)."""
        total_norm = 0.0
        for p in self.parameters():
            if p.grad is not None:
                total_norm += p.grad.data.norm(2).item() ** 2
        return total_norm ** 0.5


class CombineLayer(nn.Module):
    """
    A layer that combines outputs from multiple blocks.

    Args:
        input_dim: Total input dimension (sum of all block outputs)
        hidden_dim: Hidden layer size
        num_classes: Number of output classes
    """

    def __init__(self, input_dim: int, hidden_dim: int, num_classes: int = 10):
        super().__init__()

        self.classifier = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(x)

    def forward_multi(self, *inputs: torch.Tensor) -> torch.Tensor:
        """Concatenate multiple inputs and classify."""
        combined = torch.cat(inputs, dim=1)
        return self.classifier(combined)
