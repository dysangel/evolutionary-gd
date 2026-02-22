"""
Transformer variants for local vs end-to-end training comparison.

Two modes:
1. End-to-end: Standard transformer training
2. Local: Each layer trains with its own classification head, then combine
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple, Optional
import math


class TransformerBlock(nn.Module):
    """Single transformer encoder block with optional local head."""

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        ff_dim: int,
        dropout: float = 0.1,
        num_classes: int = 10,
        with_local_head: bool = True,
    ):
        super().__init__()

        # Attention
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=True)

        # FFN
        self.norm2 = nn.LayerNorm(embed_dim)
        self.ff = nn.Sequential(
            nn.Linear(embed_dim, ff_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ff_dim, embed_dim),
            nn.Dropout(dropout),
        )

        # Local classification head (for local training)
        self.with_local_head = with_local_head
        if with_local_head:
            self.local_head = nn.Linear(embed_dim, num_classes)

    def forward(
        self,
        x: torch.Tensor,
        return_local_logits: bool = False,
        return_features: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Args:
            x: Input tensor (batch, seq_len, embed_dim)
            return_local_logits: Whether to return local classification logits
            return_features: Whether to return features (pooled)

        Returns:
            output: Transformed tensor
            local_logits: Optional local classification logits
        """
        # Self-attention with residual
        normed = self.norm1(x)
        attn_out, _ = self.attn(normed, normed, normed)
        x = x + attn_out

        # FFN with residual
        x = x + self.ff(self.norm2(x))

        if return_features or return_local_logits:
            # Pool over sequence dimension (mean pooling)
            pooled = x.mean(dim=1)  # (batch, embed_dim)

            if return_local_logits and self.with_local_head:
                return x, self.local_head(pooled), pooled
            elif return_features:
                return x, None, pooled
            else:
                return x

        return x


class TransformerEncoder(nn.Module):
    """Standard transformer encoder with end-to-end training."""

    def __init__(
        self,
        input_dim: int = 784,
        num_classes: int = 10,
        num_layers: int = 3,
        embed_dim: int = 128,
        num_heads: int = 4,
        ff_dim: int = 256,
        dropout: float = 0.1,
        num_patches: int = 16,  # How many "tokens" to split input into
    ):
        super().__init__()

        self.embed_dim = embed_dim
        self.num_patches = num_patches
        self.patch_size = int(math.sqrt(input_dim // num_patches))

        # Patch embedding: split input into patches and embed
        # For MNIST: 784 -> 16 patches of 49 each (7x7 patches from 28x28)
        self.patch_embed = nn.Linear(input_dim // num_patches, embed_dim)

        # Learnable position embedding
        self.pos_embed = nn.Parameter(torch.randn(1, num_patches, embed_dim) * 0.02)

        # Transformer blocks
        self.blocks = nn.ModuleList([
            TransformerBlock(embed_dim, num_heads, ff_dim, dropout, with_local_head=False)
            for _ in range(num_layers)
        ])

        # Final classifier
        self.norm = nn.LayerNorm(embed_dim)
        self.classifier = nn.Linear(embed_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Flattened input (batch, 784)
        """
        batch_size = x.size(0)

        # Reshape into patches: (batch, num_patches, patch_dim)
        # For 784 with 16 patches: each patch is 49 dims
        patches = x.view(batch_size, self.num_patches, -1)

        # Embed patches
        x = self.patch_embed(patches)  # (batch, num_patches, embed_dim)

        # Add position embedding
        x = x + self.pos_embed

        # Pass through transformer blocks
        for block in self.blocks:
            x = block(x)

        # Pool and classify
        x = self.norm(x)
        pooled = x.mean(dim=1)  # (batch, embed_dim)

        return self.classifier(pooled)

    def get_gradient_norm(self) -> float:
        """Get total gradient norm for monitoring."""
        total_norm = 0.0
        for p in self.parameters():
            if p.grad is not None:
                total_norm += p.grad.data.norm(2).item() ** 2
        return total_norm ** 0.5


class LocalTransformer(nn.Module):
    """
    Transformer with local layer training.

    Each block has its own classification head and can be trained independently.
    After local training, a combine layer merges all block predictions.
    """

    def __init__(
        self,
        input_dim: int = 784,
        num_classes: int = 10,
        num_layers: int = 3,
        embed_dim: int = 128,
        num_heads: int = 4,
        ff_dim: int = 256,
        dropout: float = 0.1,
        num_patches: int = 16,
    ):
        super().__init__()

        self.embed_dim = embed_dim
        self.num_patches = num_patches
        self.num_layers = num_layers

        # Patch embedding
        self.patch_embed = nn.Linear(input_dim // num_patches, embed_dim)
        self.pos_embed = nn.Parameter(torch.randn(1, num_patches, embed_dim) * 0.02)

        # Transformer blocks WITH local heads
        self.blocks = nn.ModuleList([
            TransformerBlock(embed_dim, num_heads, ff_dim, dropout, num_classes, with_local_head=True)
            for _ in range(num_layers)
        ])

        # Combine layer (trained in phase 2)
        # Takes concatenated features from all blocks
        self.combine = nn.Linear(embed_dim * num_layers, num_classes)
        self.combine_weights = nn.Parameter(torch.ones(num_layers) / num_layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Full forward pass (used in phase 2).
        """
        batch_size = x.size(0)

        # Embed patches
        patches = x.view(batch_size, self.num_patches, -1)
        x = self.patch_embed(patches) + self.pos_embed

        # Collect features from each block
        all_features = []
        for block in self.blocks:
            x, _, features = block(x, return_local_logits=True, return_features=True)
            all_features.append(features)

        # Combine features
        combined = torch.cat(all_features, dim=-1)  # (batch, embed_dim * num_layers)
        return self.combine(combined)

    def forward_block(
        self,
        x: torch.Tensor,
        block_idx: int,
        return_features: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass through a single block (for local training).

        Args:
            x: Input (already embedded)
            block_idx: Which block to use
            return_features: Whether to return features

        Returns:
            local_logits: Classification from this block's head
            features: Pooled features (if requested)
        """
        # Pass through blocks up to block_idx
        for i in range(block_idx + 1):
            if i == block_idx:
                x, local_logits, features = self.blocks[i](
                    x, return_local_logits=True, return_features=True
                )
            else:
                x = self.blocks[i](x)

        if return_features:
            return local_logits, features
        return local_logits

    def embed_input(self, x: torch.Tensor) -> torch.Tensor:
        """Embed raw input into transformer space."""
        batch_size = x.size(0)
        patches = x.view(batch_size, self.num_patches, -1)
        return self.patch_embed(patches) + self.pos_embed

    def freeze_blocks(self):
        """Freeze all blocks for phase 2 training."""
        for block in self.blocks:
            for param in block.parameters():
                param.requires_grad = False
        self.patch_embed.requires_grad_(False)
        self.pos_embed.requires_grad_(False)

    def unfreeze_blocks(self):
        """Unfreeze all blocks."""
        for block in self.blocks:
            for param in block.parameters():
                param.requires_grad = True
        self.patch_embed.requires_grad_(True)
        self.pos_embed.requires_grad_(True)


class ParallelTransformer(nn.Module):
    """
    Parallel transformer branches with local training.

    Like ParallelBranches but with transformer encoders:
    - Multiple transformer encoders see the SAME embedded input
    - Each encoder has its own classification head (local training)
    - Combine layer merges all predictions
    """

    def __init__(
        self,
        input_dim: int = 784,
        num_classes: int = 10,
        num_branches: int = 3,
        num_layers_per_branch: int = 2,
        embed_dim: int = 128,
        num_heads: int = 4,
        ff_dim: int = 256,
        dropout: float = 0.1,
        num_patches: int = 16,
    ):
        super().__init__()

        self.num_branches = num_branches
        self.embed_dim = embed_dim
        self.num_patches = num_patches

        # Shared patch embedding
        self.patch_embed = nn.Linear(input_dim // num_patches, embed_dim)
        self.pos_embed = nn.Parameter(torch.randn(1, num_patches, embed_dim) * 0.02)

        # Parallel transformer branches
        self.branches = nn.ModuleList()
        for _ in range(num_branches):
            branch = nn.ModuleDict({
                'blocks': nn.ModuleList([
                    TransformerBlock(embed_dim, num_heads, ff_dim, dropout, num_classes, with_local_head=False)
                    for _ in range(num_layers_per_branch)
                ]),
                'norm': nn.LayerNorm(embed_dim),
                'head': nn.Linear(embed_dim, num_classes),
            })
            self.branches.append(branch)

        # Combine layer
        self.combine = nn.Linear(embed_dim * num_branches, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Full forward pass (used in phase 2)."""
        batch_size = x.size(0)

        # Embed patches
        patches = x.view(batch_size, self.num_patches, -1)
        embedded = self.patch_embed(patches) + self.pos_embed

        # Collect features from each branch
        all_features = []
        for branch in self.branches:
            x = embedded
            for block in branch['blocks']:
                x = block(x)
            x = branch['norm'](x)
            pooled = x.mean(dim=1)  # (batch, embed_dim)
            all_features.append(pooled)

        # Combine features
        combined = torch.cat(all_features, dim=-1)
        return self.combine(combined)

    def forward_branch(self, x: torch.Tensor, branch_idx: int) -> torch.Tensor:
        """Forward pass through a single branch (for local training)."""
        batch_size = x.size(0)

        # Embed patches
        patches = x.view(batch_size, self.num_patches, -1)
        embedded = self.patch_embed(patches) + self.pos_embed

        # Forward through this branch
        branch = self.branches[branch_idx]
        h = embedded
        for block in branch['blocks']:
            h = block(h)
        h = branch['norm'](h)
        pooled = h.mean(dim=1)

        return branch['head'](pooled)

    def freeze_branches(self):
        """Freeze all branches for phase 2 training."""
        for branch in self.branches:
            for param in branch.parameters():
                param.requires_grad = False
        self.patch_embed.requires_grad_(False)
        self.pos_embed.requires_grad_(False)

    def unfreeze_branches(self):
        """Unfreeze all branches."""
        for branch in self.branches:
            for param in branch.parameters():
                param.requires_grad = True
        self.patch_embed.requires_grad_(True)
        self.pos_embed.requires_grad_(True)


class LocalTransformerTrainer:
    """Trainer for local transformer with two-phase training."""

    def __init__(self, model: LocalTransformer, lr: float = 0.001):
        self.model = model
        self.lr = lr

        # Separate optimizers for each block
        self.block_optimizers = [
            torch.optim.Adam(block.parameters(), lr=lr)
            for block in model.blocks
        ]

        # Optimizer for combine layer
        self.combine_optimizer = None

    def train_blocks_step(
        self,
        x: torch.Tensor,
        target: torch.Tensor,
        criterion: nn.Module,
    ) -> dict:
        """
        Train all blocks locally in a single step.

        Each block sees the same input and produces its own prediction.
        """
        # Embed input once
        embedded = self.model.embed_input(x)

        total_loss = 0
        individual_losses = []
        all_correct = []
        batch_size = x.size(0)

        for idx, (block, optimizer) in enumerate(zip(self.model.blocks, self.block_optimizers)):
            optimizer.zero_grad()

            # Forward through this block
            if idx == 0:
                block_input = embedded
            else:
                # For later blocks, pass through previous blocks WITHOUT gradient
                # This ensures each block only trains on its own computation
                with torch.no_grad():
                    block_input = embedded
                    for i in range(idx):
                        block_input = self.model.blocks[i](block_input)

            _, logits, _ = block(block_input, return_local_logits=True, return_features=True)

            # Local loss
            loss = criterion(logits, target)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            individual_losses.append(loss.item())

            # Track accuracy
            pred = logits.argmax(dim=1)
            all_correct.append(pred.eq(target).float().mean().item())

        return {
            "total_loss": total_loss / self.model.num_layers,
            "individual_losses": individual_losses,
            "individual_accs": all_correct,
        }

    def train_combine_step(
        self,
        x: torch.Tensor,
        target: torch.Tensor,
        criterion: nn.Module,
    ) -> dict:
        """Train combine layer only (blocks frozen)."""
        self.combine_optimizer.zero_grad()

        output = self.model(x)
        loss = criterion(output, target)
        loss.backward()
        self.combine_optimizer.step()

        pred = output.argmax(dim=1)
        accuracy = pred.eq(target).float().mean().item()

        return {
            "loss": loss.item(),
            "accuracy": accuracy,
        }

    def freeze_blocks(self):
        """Freeze blocks and setup combine optimizer."""
        self.model.freeze_blocks()
        self.combine_optimizer = torch.optim.Adam(
            list(self.model.combine.parameters()) + [self.model.combine_weights],
            lr=self.lr
        )

    def unfreeze_blocks(self):
        """Unfreeze blocks."""
        self.model.unfreeze_blocks()
