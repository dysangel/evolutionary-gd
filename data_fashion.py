"""
Fashion-MNIST data loader.

Same format as MNIST (28x28 grayscale, 10 classes) but harder.
Good MLP accuracy: ~89-90%
"""
import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from pathlib import Path


def _flatten(x):
    """Helper function for flattening (picklable, unlike lambda)."""
    return x.view(-1)


def get_fashion_mnist_loaders(
    batch_size: int = 64,
    flatten: bool = True,
    data_dir: str = "./data",
    num_workers: int = 4,
) -> tuple:
    """
    Get Fashion-MNIST train and test loaders.

    Args:
        batch_size: Batch size
        flatten: If True, flatten images to (batch, 784)
        data_dir: Directory to store data
        num_workers: Number of data loading workers

    Returns:
        (train_loader, test_loader)
    """
    data_path = Path(data_dir)
    data_path.mkdir(parents=True, exist_ok=True)

    # Transforms
    if flatten:
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Lambda(_flatten),  # Use picklable function
        ])
    else:
        transform = transforms.Compose([
            transforms.ToTensor(),
        ])

    # Load datasets
    print("Loading Fashion-MNIST...")

    train_dataset = datasets.FashionMNIST(
        root=data_dir,
        train=True,
        download=True,
        transform=transform,
    )

    test_dataset = datasets.FashionMNIST(
        root=data_dir,
        train=False,
        download=True,
        transform=transform,
    )

    # Create loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )

    print(f"Training samples: {len(train_dataset)}")
    print(f"Test samples: {len(test_dataset)}")

    return train_loader, test_loader


# Class names for Fashion-MNIST
FASHION_CLASSES = [
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot",
]


if __name__ == "__main__":
    # Quick test
    train_loader, test_loader = get_fashion_mnist_loaders(batch_size=64)

    # Get a batch
    images, labels = next(iter(train_loader))
    print(f"Batch shape: {images.shape}")
    print(f"Labels shape: {labels.shape}")
    print(f"Sample labels: {labels[:10]}")
    print(f"Sample classes: {[FASHION_CLASSES[l] for l in labels[:10]]}")
