"""
Parallel branches architecture (Architecture B).

Three independent blocks process the input in parallel,
then outputs are combined for final classification.
"""
import torch
import torch.nn as nn
from .block import TrainableBlock, CombineLayer


class ParallelBranches(nn.Module):
    """
    Architecture B: Parallel branches with local training.

    ```
        ┌── [Block 1] ──┐
        │               │
    Input ── [Block 2] ──┼── [Combine] → Output
        │               │
        └── [Block 3] ──┘
    ```

    Each block:
    - Processes full input independently
    - Has its own local classifier head (trains to predict digit)
    - Gradients stay local (only update that block's weights)

    Training phases:
    1. Train all blocks with local heads simultaneously
    2. Freeze blocks, train combine layer
    3. (Optional) Fine-tune end-to-end

    Args:
        input_dim: Input feature dimension
        hidden_dim: Hidden dimension per block
        block_output_dim: Output dimension per block
        num_classes: Number of output classes
        num_branches: Number of parallel branches
    """

    def __init__(
        self,
        input_dim: int = 784,
        hidden_dim: int = 128,
        block_output_dim: int = 64,
        num_classes: int = 10,
        num_branches: int = 3,
    ):
        super().__init__()

        self.num_branches = num_branches
        self.input_dim = input_dim
        self.block_output_dim = block_output_dim

        # Create parallel blocks
        self.blocks = nn.ModuleList([
            TrainableBlock(
                input_dim=input_dim,
                hidden_dim=hidden_dim,
                output_dim=block_output_dim,
                num_classes=num_classes,
            )
            for _ in range(num_branches)
        ])

        # Combine layer: takes concatenated block outputs
        combine_input_dim = block_output_dim * num_branches
        self.combine = CombineLayer(
            input_dim=combine_input_dim,
            hidden_dim=hidden_dim,
            num_classes=num_classes,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through all branches and combine.

        Args:
            x: Input tensor of shape (batch, input_dim)

        Returns:
            Final classification logits
        """
        # Process through each block
        block_outputs = [block(x) for block in self.blocks]

        # Combine and classify
        return self.combine.forward_multi(*block_outputs)

    def get_block_outputs(self, x: torch.Tensor) -> list[torch.Tensor]:
        """Get individual block outputs (for analysis)."""
        return [block(x) for block in self.blocks]

    def get_local_losses(
        self,
        x: torch.Tensor,
        target: torch.Tensor,
        criterion: nn.Module = None,
    ) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        """
        Compute local losses for each block.

        This is the key method for independent training.
        Each block gets its own loss based on its local head.

        Args:
            x: Input tensor
            target: Target labels
            criterion: Loss function

        Returns:
            (losses, features) - lists of losses and features per block
        """
        losses = []
        features = []

        for block in self.blocks:
            loss, feat = block.get_local_loss(x, target, criterion)
            losses.append(loss)
            features.append(feat)

        return losses, features

    def freeze_blocks(self):
        """Freeze all blocks for combine-only training."""
        for block in self.blocks:
            block.freeze()

    def unfreeze_blocks(self):
        """Unfreeze all blocks."""
        for block in self.blocks:
            block.unfreeze()

    def get_block_gradient_norms(self) -> list[float]:
        """Get gradient norms for each block."""
        return [block.get_gradient_norm() for block in self.blocks]


class ParallelBranchesTrainer:
    """
    Helper class for training ParallelBranches with local training.

    Handles the two-phase training:
    1. Train blocks locally
    2. Train combine layer (blocks frozen)
    """

    def __init__(self, model: ParallelBranches, lr: float = 0.001):
        self.model = model

        # Separate optimizers for blocks and combine layer
        self.block_params = [p for block in model.blocks for p in block.parameters()]
        self.combine_params = list(model.combine.parameters())

        self.optimizer_blocks = torch.optim.Adam(self.block_params, lr=lr)
        self.optimizer_combine = torch.optim.Adam(self.combine_params, lr=lr)

    def train_blocks_step(
        self,
        x: torch.Tensor,
        target: torch.Tensor,
        criterion: nn.Module = None,
    ) -> dict:
        """
        One training step for blocks (local training).

        Each block trains independently using its local head.
        Gradients do NOT flow between blocks.
        """
        self.optimizer_blocks.zero_grad()

        losses, features = self.model.get_local_losses(x, target, criterion)

        # Backward for each block separately (key: isolated gradients)
        total_loss = 0
        for i, loss in enumerate(losses):
            loss.backward(retain_graph=True)  # Keep graph for other blocks
            total_loss += loss.item()

        self.optimizer_blocks.step()

        return {
            "total_loss": total_loss / len(losses),
            "individual_losses": [l.item() for l in losses],
            "gradient_norms": self.model.get_block_gradient_norms(),
        }

    def train_combine_step(
        self,
        x: torch.Tensor,
        target: torch.Tensor,
        criterion: nn.Module = None,
    ) -> dict:
        """
        One training step for combine layer (blocks frozen).
        """
        if criterion is None:
            criterion = nn.CrossEntropyLoss()

        self.optimizer_combine.zero_grad()

        output = self.model(x)
        loss = criterion(output, target)
        loss.backward()
        self.optimizer_combine.step()

        return {
            "loss": loss.item(),
            "accuracy": (output.argmax(dim=1) == target).float().mean().item(),
        }

    def freeze_blocks(self):
        self.model.freeze_blocks()

    def unfreeze_blocks(self):
        self.model.unfreeze_blocks()
