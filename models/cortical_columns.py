"""
Cortical Column Architecture - Many small networks that vote.

Inspired by cortical column hypothesis and Thousand Brains Theory:
- Many small columns (~30), each a tiny network
- All columns see same input
- Simple averaging of predictions (no learned combine layer)
- Redundancy provides robustness
- Enables continual learning (freeze old, add new columns)
"""
import torch
import torch.nn as nn
from typing import List, Optional
from functools import wraps

# Check for vmap availability (PyTorch 2.0+)
try:
    from torch.func import vmap
    HAS_VMAP = True
except ImportError:
    HAS_VMAP = False


class CorticalColumn(nn.Module):
    """
    A single small cortical column - tiny MLP.

    Parameters (hidden_dim=32):
    - 784 * 32 = 25,088 (first layer)
    - 32 * 10 = 320 (output layer)
    - biases: 32 + 10 = 42
    - Total: ~25,450 params per column

    Args:
        input_dim: Input feature dimension (784 for MNIST)
        hidden_dim: Hidden layer size
        num_classes: Number of output classes
    """

    def __init__(
        self,
        input_dim: int = 784,
        hidden_dim: int = 32,
        num_classes: int = 10,
    ):
        super().__init__()

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_classes = num_classes

        # Simple 2-layer network
        self.layers = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass, returns logits."""
        return self.layers(x)

    def count_params(self) -> int:
        """Count parameters in this column."""
        return sum(p.numel() for p in self.parameters())


class CorticalColumnModel(nn.Module):
    """
    Many small columns that vote on predictions.

    Architecture:
    ```
        ┌── [Column 1] ──┐
        │                 │
    Input ── [Column 2] ──┼── Average ── Output
        │                 │
        └── [Column N] ──┘
    ```

    Key features:
    - All columns see same input
    - Each column predicts independently
    - Simple average of predictions (no learned weights)
    - Columns can be frozen/added for continual learning

    Args:
        num_columns: Number of parallel columns
        input_dim: Input feature dimension
        hidden_dim: Hidden layer size per column
        num_classes: Number of output classes
    """

    def __init__(
        self,
        num_columns: int = 30,
        input_dim: int = 784,
        hidden_dim: int = 32,
        num_classes: int = 10,
    ):
        super().__init__()

        self.num_columns = num_columns
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_classes = num_classes

        # Create columns
        self.columns = nn.ModuleList([
            CorticalColumn(input_dim, hidden_dim, num_classes)
            for _ in range(num_columns)
        ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass: each column votes, average predictions.

        Args:
            x: Input tensor of shape (batch, input_dim)

        Returns:
            Averaged logits of shape (batch, num_classes)
        """
        # Get prediction from each column
        votes = [col(x) for col in self.columns]

        # Stack and average (simple voting, no learned weights)
        stacked = torch.stack(votes, dim=0)  # (num_columns, batch, num_classes)
        return stacked.mean(dim=0)  # (batch, num_classes)

    def forward_column(self, x: torch.Tensor, idx: int) -> torch.Tensor:
        """Get prediction from a single column."""
        return self.columns[idx](x)

    def forward_subset(self, x: torch.Tensor, indices: List[int]) -> torch.Tensor:
        """Get averaged prediction from a subset of columns."""
        votes = [self.columns[i](x) for i in indices]
        return torch.stack(votes, dim=0).mean(dim=0)

    def freeze_columns(self, indices: List[int]):
        """Freeze specific columns (for continual learning)."""
        for i in indices:
            for param in self.columns[i].parameters():
                param.requires_grad = False

    def unfreeze_columns(self, indices: List[int]):
        """Unfreeze specific columns."""
        for i in indices:
            for param in self.columns[i].parameters():
                param.requires_grad = True

    def freeze_all_columns(self):
        """Freeze all columns."""
        for col in self.columns:
            for param in col.parameters():
                param.requires_grad = False

    def add_columns(self, n_new: int) -> int:
        """
        Add new columns to the model (for continual learning).

        Returns:
            Starting index of new columns
        """
        start_idx = len(self.columns)

        # Get device from existing columns if any
        device = next(self.parameters()).device if len(self.columns) > 0 else None

        for _ in range(n_new):
            new_col = CorticalColumn(self.input_dim, self.hidden_dim, self.num_classes)
            if device is not None:
                new_col = new_col.to(device)
            self.columns.append(new_col)
        self.num_columns = len(self.columns)
        return start_idx

    def get_column_accuracy(self, x: torch.Tensor, target: torch.Tensor) -> List[float]:
        """Get accuracy of each individual column."""
        accuracies = []
        with torch.no_grad():
            for col in self.columns:
                pred = col(x).argmax(dim=1)
                acc = (pred == target).float().mean().item()
                accuracies.append(acc)
        return accuracies

    def count_params(self) -> int:
        """Count total parameters."""
        return sum(p.numel() for p in self.parameters())

    def count_params_per_column(self) -> int:
        """Count parameters per column."""
        if len(self.columns) > 0:
            return self.columns[0].count_params()
        return 0


class CorticalColumnTrainer:
    """
    Trainer for CorticalColumnModel with support for:
    - End-to-end training (all columns together)
    - Local training (each column independently)
    - Continual learning (freeze old, train new)
    """

    def __init__(self, model: CorticalColumnModel, lr: float = 0.001):
        self.model = model
        self.lr = lr

        # Single optimizer for all columns
        self.optimizer = torch.optim.Adam(model.parameters(), lr=lr)

        # Per-column optimizers for local training
        self.column_optimizers = [
            torch.optim.Adam(col.parameters(), lr=lr)
            for col in model.columns
        ]

    def train_e2e_step(
        self,
        x: torch.Tensor,
        target: torch.Tensor,
        criterion: nn.Module = None,
    ) -> dict:
        """
        End-to-end training step: all columns see same loss, update together.
        """
        if criterion is None:
            criterion = nn.CrossEntropyLoss()

        self.optimizer.zero_grad()

        output = self.model(x)
        loss = criterion(output, target)
        loss.backward()
        self.optimizer.step()

        return {
            "loss": loss.item(),
            "accuracy": (output.argmax(dim=1) == target).float().mean().item(),
        }

    def train_local_step(
        self,
        x: torch.Tensor,
        target: torch.Tensor,
        criterion: nn.Module = None,
    ) -> dict:
        """
        Local training step: each column trains independently.

        Each column gets its own loss and optimizer step.
        No gradient flow between columns.
        """
        if criterion is None:
            criterion = nn.CrossEntropyLoss()

        losses = []
        accuracies = []

        for idx, (col, opt) in enumerate(zip(self.model.columns, self.column_optimizers)):
            opt.zero_grad()

            output = col(x)
            loss = criterion(output, target)
            loss.backward()
            opt.step()

            losses.append(loss.item())
            accuracies.append((output.argmax(dim=1) == target).float().mean().item())

        # Also compute ensemble accuracy
        with torch.no_grad():
            ensemble_output = self.model(x)
            ensemble_acc = (ensemble_output.argmax(dim=1) == target).float().mean().item()

        return {
            "mean_loss": sum(losses) / len(losses),
            "individual_losses": losses,
            "individual_accuracies": accuracies,
            "ensemble_accuracy": ensemble_acc,
        }

    def freeze_all(self):
        """Freeze all columns."""
        self.model.freeze_all_columns()

    def unfreeze_all(self):
        """Unfreeze all columns."""
        for col in self.model.columns:
            for param in col.parameters():
                param.requires_grad = True

    def setup_new_columns(self, n_new: int) -> int:
        """
        Add new columns and create optimizers for them.

        Returns:
            Starting index of new columns
        """
        start_idx = self.model.add_columns(n_new)

        # Add optimizers for new columns
        for i in range(start_idx, len(self.model.columns)):
            self.column_optimizers.append(
                torch.optim.Adam(self.model.columns[i].parameters(), lr=self.lr)
            )

        # Update main optimizer
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr)

        return start_idx


class ParallelCorticalColumnModel(nn.Module):
    """
    GPU-optimized cortical columns using batched matrix operations.

    Instead of N separate column modules, uses single batched parameters:
    - weight1: (num_columns, hidden_dim, input_dim)
    - weight2: (num_columns, num_classes, hidden_dim)

    This allows a single matmul call that processes all columns in parallel,
    which is much more efficient on GPU than N sequential matmuls.
    """

    def __init__(
        self,
        num_columns: int = 30,
        input_dim: int = 784,
        hidden_dim: int = 32,
        num_classes: int = 10,
    ):
        super().__init__()

        self.num_columns = num_columns
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_classes = num_classes

        # Batched parameters: (num_columns, out_features, in_features)
        # Using separate parameters instead of nn.Linear for true batching
        self.weight1 = nn.Parameter(torch.randn(num_columns, hidden_dim, input_dim) * 0.01)
        self.bias1 = nn.Parameter(torch.zeros(num_columns, hidden_dim))

        self.weight2 = nn.Parameter(torch.randn(num_columns, num_classes, hidden_dim) * 0.01)
        self.bias2 = nn.Parameter(torch.zeros(num_columns, num_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Batched forward pass - all columns processed in parallel.

        Args:
            x: Input tensor of shape (batch, input_dim)

        Returns:
            Averaged logits of shape (batch, num_classes)
        """
        batch_size = x.shape[0]

        # Expand input: (batch, input_dim) -> (num_columns, batch, input_dim)
        x_expanded = x.unsqueeze(0).expand(self.num_columns, -1, -1)

        # First layer: batched matmul
        # (num_columns, batch, input_dim) @ (num_columns, input_dim, hidden_dim)
        # -> (num_columns, batch, hidden_dim)
        h = torch.bmm(x_expanded, self.weight1.transpose(1, 2)) + self.bias1.unsqueeze(1)
        h = torch.relu(h)

        # Second layer: batched matmul
        # (num_columns, batch, hidden_dim) @ (num_columns, hidden_dim, num_classes)
        # -> (num_columns, batch, num_classes)
        out = torch.bmm(h, self.weight2.transpose(1, 2)) + self.bias2.unsqueeze(1)

        # Average across columns: (num_columns, batch, num_classes) -> (batch, num_classes)
        return out.mean(dim=0)

    def forward_subset(self, x: torch.Tensor, indices: List[int]) -> torch.Tensor:
        """Get averaged prediction from a subset of columns."""
        batch_size = x.shape[0]
        n_subset = len(indices)

        # Index into batched weights
        w1 = self.weight1[indices]  # (n_subset, hidden_dim, input_dim)
        b1 = self.bias1[indices]    # (n_subset, hidden_dim)
        w2 = self.weight2[indices]  # (n_subset, num_classes, hidden_dim)
        b2 = self.bias2[indices]    # (n_subset, num_classes)

        # Expand input
        x_expanded = x.unsqueeze(0).expand(n_subset, -1, -1)

        # Forward
        h = torch.bmm(x_expanded, w1.transpose(1, 2)) + b1.unsqueeze(1)
        h = torch.relu(h)
        out = torch.bmm(h, w2.transpose(1, 2)) + b2.unsqueeze(1)

        return out.mean(dim=0)

    def count_params(self) -> int:
        """Count total parameters."""
        return sum(p.numel() for p in self.parameters())

    def count_params_per_column(self) -> int:
        """Count parameters per column."""
        return (self.input_dim * self.hidden_dim + self.hidden_dim +
                self.hidden_dim * self.num_classes + self.num_classes)
