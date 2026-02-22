"""
2-Row Grid architecture with mixing (Architecture C).

Row 1 processes input, outputs are mixed, Row 2 processes the mixed signal.
Each block trains independently using local classifier heads.
"""
import torch
import torch.nn as nn
from .block import TrainableBlock, CombineLayer


class MixingLayer(nn.Module):
    """
    Mixes outputs from Row 1 blocks for Row 2 input.

    Supports different mixing strategies:
    - concat: Concatenate all outputs, project to Row 2 input size
    - average: Simple average of outputs
    - attention: Learnable attention-weighted combination
    """

    def __init__(
        self,
        input_dim_per_block: int,
        num_inputs: int,
        output_dim_per_block: int,
        mixing_type: str = "concat",
    ):
        super().__init__()

        self.mixing_type = mixing_type
        self.num_inputs = num_inputs
        self.input_dim_per_block = input_dim_per_block
        self.output_dim_per_block = output_dim_per_block

        if mixing_type == "concat":
            # Concatenate all, project to each block's input
            total_input = input_dim_per_block * num_inputs
            self.project = nn.Linear(total_input, output_dim_per_block * num_inputs)

        elif mixing_type == "attention":
            # Learnable attention weights for combining
            self.attention = nn.Sequential(
                nn.Linear(input_dim_per_block, 64),
                nn.ReLU(),
                nn.Linear(64, 1),
            )
            # Project to output
            self.project = nn.Linear(input_dim_per_block, output_dim_per_block)

        elif mixing_type == "average":
            # Simple average - just need to handle dimension
            assert input_dim_per_block == output_dim_per_block, \
                "Average mixing requires same input/output dims"

    def forward(self, inputs: list[torch.Tensor]) -> list[torch.Tensor]:
        """
        Mix inputs and return outputs for Row 2 blocks.

        Args:
            inputs: List of tensors, one per Row 1 block

        Returns:
            List of tensors, one per Row 2 block
        """
        batch_size = inputs[0].size(0)

        if self.mixing_type == "concat":
            # Concatenate all, project, split
            combined = torch.cat(inputs, dim=1)
            projected = self.project(combined)
            # Split into separate outputs for each Row 2 block
            outputs = projected.chunk(self.num_inputs, dim=1)
            return list(outputs)

        elif self.mixing_type == "attention":
            # Stack inputs: (batch, num_blocks, dim)
            stacked = torch.stack(inputs, dim=1)
            # Compute attention weights
            attn_scores = self.attention(stacked).squeeze(-1)  # (batch, num_blocks)
            attn_weights = torch.softmax(attn_scores, dim=1)
            # Weighted sum
            weighted = (stacked * attn_weights.unsqueeze(-1)).sum(dim=1)
            # Project for each Row 2 block (share the same mixed signal)
            projected = self.project(weighted)
            return [projected for _ in range(self.num_inputs)]

        elif self.mixing_type == "average":
            # Simple average
            averaged = torch.stack(inputs, dim=1).mean(dim=1)
            return [averaged for _ in range(self.num_inputs)]

        else:
            raise ValueError(f"Unknown mixing type: {self.mixing_type}")


class GridNetwork(nn.Module):
    """
    Architecture C: 2-row grid with mixing between rows.

    ```
    Row 1: [Block A1]  [Block A2]  [Block A3]
                 ↓  mixing  ↓
    Row 2: [Block B1]  [Block B2]  [Block B3]
                 ↓
            [Combine] → Output
    ```

    Each block has a local classifier head and trains independently.
    The mixing layer allows information flow between rows without
    gradients flowing back (forward-only communication).

    Args:
        input_dim: Input feature dimension (784 for MNIST)
        hidden_dim: Hidden dimension per block
        block_output_dim: Output dimension per block
        num_classes: Number of output classes
        num_blocks_per_row: Number of blocks in each row
        mixing_type: How to mix Row 1 outputs ("concat", "attention", "average")
    """

    def __init__(
        self,
        input_dim: int = 784,
        hidden_dim: int = 128,
        block_output_dim: int = 64,
        num_classes: int = 10,
        num_blocks_per_row: int = 3,
        mixing_type: str = "concat",
    ):
        super().__init__()

        self.num_blocks_per_row = num_blocks_per_row
        self.mixing_type = mixing_type

        # Row 1: Process raw input
        self.row1_blocks = nn.ModuleList([
            TrainableBlock(
                input_dim=input_dim,
                hidden_dim=hidden_dim,
                output_dim=block_output_dim,
                num_classes=num_classes,
            )
            for _ in range(num_blocks_per_row)
        ])

        # Mixing layer
        self.mixing = MixingLayer(
            input_dim_per_block=block_output_dim,
            num_inputs=num_blocks_per_row,
            output_dim_per_block=block_output_dim,
            mixing_type=mixing_type,
        )

        # Row 2: Process mixed signal
        self.row2_blocks = nn.ModuleList([
            TrainableBlock(
                input_dim=block_output_dim,
                hidden_dim=hidden_dim,
                output_dim=block_output_dim,
                num_classes=num_classes,
            )
            for _ in range(num_blocks_per_row)
        ])

        # Combine layer
        combine_input_dim = block_output_dim * num_blocks_per_row
        self.combine = CombineLayer(
            input_dim=combine_input_dim,
            hidden_dim=hidden_dim,
            num_classes=num_classes,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Full forward pass through the grid.

        Note: During local training, we use get_local_losses() instead.
        """
        # Row 1
        row1_outputs = [block(x) for block in self.row1_blocks]

        # Mix
        row2_inputs = self.mixing(row1_outputs)

        # Row 2
        row2_outputs = [block(inp) for block, inp in zip(self.row2_blocks, row2_inputs)]

        # Combine
        return self.combine.forward_multi(*row2_outputs)

    def get_local_losses(
        self,
        x: torch.Tensor,
        target: torch.Tensor,
        criterion: nn.Module = None,
    ) -> tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]]:
        """
        Compute local losses for all blocks.

        This is the key method for independent training.
        Each block gets its own loss based on its local head.

        Args:
            x: Input tensor
            target: Target labels
            criterion: Loss function

        Returns:
            (row1_losses, row2_losses, row2_features)
        """
        if criterion is None:
            criterion = nn.CrossEntropyLoss()

        # Row 1: Each block processes input and computes local loss
        row1_losses = []
        row1_outputs = []
        for block in self.row1_blocks:
            loss, feat = block.get_local_loss(x, target, criterion)
            row1_losses.append(loss)
            row1_outputs.append(feat)

        # Mix (no gradients needed here for Row 1 training)
        with torch.no_grad():
            row2_inputs = self.mixing(row1_outputs)

        # Row 2: Each block processes mixed input and computes local loss
        row2_losses = []
        row2_features = []
        for block, inp in zip(self.row2_blocks, row2_inputs):
            loss, feat = block.get_local_loss(inp, target, criterion)
            row2_losses.append(loss)
            row2_features.append(feat)

        return row1_losses, row2_losses, row2_features

    def freeze_all_blocks(self):
        """Freeze all blocks for combine-only training."""
        for block in self.row1_blocks:
            block.freeze()
        for block in self.row2_blocks:
            block.freeze()

    def unfreeze_all_blocks(self):
        """Unfreeze all blocks."""
        for block in self.row1_blocks:
            block.unfreeze()
        for block in self.row2_blocks:
            block.unfreeze()

    def get_all_gradient_norms(self) -> dict:
        """Get gradient norms for all blocks."""
        return {
            "row1": [b.get_gradient_norm() for b in self.row1_blocks],
            "row2": [b.get_gradient_norm() for b in self.row2_blocks],
        }


class GridNetworkTrainer:
    """
    Helper class for training GridNetwork with local training.
    """

    def __init__(self, model: GridNetwork, lr: float = 0.001):
        self.model = model

        # Collect parameters
        self.row1_params = [p for b in model.row1_blocks for p in b.parameters()]
        self.row2_params = [p for b in model.row2_blocks for p in b.parameters()]
        self.mixing_params = list(model.mixing.parameters())
        self.combine_params = list(model.combine.parameters())

        # Separate optimizers
        self.optimizer_row1 = torch.optim.Adam(self.row1_params, lr=lr)
        self.optimizer_row2 = torch.optim.Adam(self.row2_params, lr=lr)
        self.optimizer_mixing = torch.optim.Adam(self.mixing_params, lr=lr)
        self.optimizer_combine = torch.optim.Adam(self.combine_params, lr=lr)

    def train_blocks_step(
        self,
        x: torch.Tensor,
        target: torch.Tensor,
        criterion: nn.Module = None,
    ) -> dict:
        """
        One training step for all blocks (local training).

        Train Row 1 and Row 2 blocks independently.
        """
        if criterion is None:
            criterion = nn.CrossEntropyLoss()

        # Zero all block gradients
        self.optimizer_row1.zero_grad()
        self.optimizer_row2.zero_grad()

        # Get local losses
        row1_losses, row2_losses, _ = self.model.get_local_losses(x, target, criterion)

        # Backward for each block
        total_loss = 0

        for loss in row1_losses:
            loss.backward(retain_graph=True)
            total_loss += loss.item()

        for loss in row2_losses:
            loss.backward(retain_graph=True)
            total_loss += loss.item()

        # Step optimizers
        self.optimizer_row1.step()
        self.optimizer_row2.step()

        return {
            "total_loss": total_loss / (len(row1_losses) + len(row2_losses)),
            "row1_losses": [l.item() for l in row1_losses],
            "row2_losses": [l.item() for l in row2_losses],
            "gradient_norms": self.model.get_all_gradient_norms(),
        }

    def train_combine_step(
        self,
        x: torch.Tensor,
        target: torch.Tensor,
        criterion: nn.Module = None,
    ) -> dict:
        """One training step for combine layer (blocks frozen)."""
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
        self.model.freeze_all_blocks()

    def unfreeze_blocks(self):
        self.model.unfreeze_all_blocks()
