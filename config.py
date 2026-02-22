"""
Configuration for Independent Block-wise Training experiments.
All hyperparameters centralized here for easy experimentation.
"""
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Config:
    """Base configuration for all experiments."""

    # Paths
    data_dir: Path = field(default_factory=lambda: Path("./data"))
    output_dir: Path = field(default_factory=lambda: Path("./outputs"))

    # Training
    batch_size: int = 64
    num_epochs: int = 20
    learning_rate: float = 0.001

    # Model
    input_dim: int = 784  # 28x28 MNIST
    num_classes: int = 10
    hidden_dim: int = 128  # per block

    # Logging
    log_interval: int = 100

    def __post_init__(self):
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.output_dir.mkdir(parents=True, exist_ok=True)


@dataclass
class BaselineConfig(Config):
    """Configuration for baseline sequential MLP."""
    model_name: str = "baseline"
    num_layers: int = 3  # matches total params of experimental models


@dataclass
class ParallelConfig(Config):
    """Configuration for parallel branches architecture."""
    model_name: str = "parallel"
    num_branches: int = 3
    # Each branch: input -> hidden -> local_head
    # Combine: concat(branches) -> hidden -> output


@dataclass
class GridConfig(Config):
    """Configuration for 2-row grid with mixing."""
    model_name: str = "grid"
    num_blocks_per_row: int = 3
    mixing_type: str = "concat"  # "concat", "attention", or "average"
    # Row 1: 3 blocks processing input
    # Row 2: 3 blocks processing mixed Row 1 outputs


# Convenience function to get config by name
def get_config(model_type: str) -> Config:
    configs = {
        "baseline": BaselineConfig,
        "parallel": ParallelConfig,
        "grid": GridConfig,
    }
    if model_type not in configs:
        raise ValueError(f"Unknown model type: {model_type}. Choose from {list(configs.keys())}")
    return configs[model_type]()
