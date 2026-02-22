"""
MNIST data loading utilities.

Supports two backends:
1. torchvision (default, may have download issues)
2. openml (more robust downloading)
"""
import torch
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets, transforms
import numpy as np


def get_mnist_loaders(
    data_dir: str = "./data",
    batch_size: int = 64,
    num_workers: int = 4,
    flatten: bool = True,
    use_openml: bool = True,  # Default to OpenML for reliability
) -> tuple[DataLoader, DataLoader]:
    """
    Get MNIST train and test data loaders.

    Args:
        data_dir: Directory to store/load MNIST data
        batch_size: Batch size for loaders
        num_workers: Number of worker processes
        flatten: If True, flatten 28x28 images to 784 vectors
        use_openml: If True, use OpenML backend (more reliable downloads)

    Returns:
        (train_loader, test_loader)
    """
    if use_openml:
        return _get_mnist_openml(batch_size, num_workers, flatten)
    else:
        return _get_mnist_torchvision(data_dir, batch_size, num_workers, flatten)


def _get_mnist_openml(
    batch_size: int,
    num_workers: int,
    flatten: bool,
) -> tuple[DataLoader, DataLoader]:
    """Load MNIST via OpenML (more reliable downloading)."""
    import openml

    print("Loading MNIST via OpenML...")

    # OpenML caches automatically
    dataset = openml.datasets.get_dataset(554)  # MNIST dataset ID
    df, _, _, _ = dataset.get_data(dataset_format='dataframe')

    # OpenML MNIST: 785 columns (784 pixels + 1 class label in 'class' column)
    X = df.iloc[:, :-1].values.astype(np.float32)  # All pixel columns
    y = df.iloc[:, -1].values.astype(np.int64)  # Class column

    # Reshape to images
    X = X.reshape(-1, 28, 28)  # Images

    # Normalize to [-1, 1]
    X = (X / 127.5) - 1.0

    # Train/test split (OpenML MNIST is already split: first 60k train, last 10k test)
    X_train, X_test = X[:60000], X[60000:]
    y_train, y_test = y[:60000], y[60000:]

    if flatten:
        X_train = X_train.reshape(-1, 784)
        X_test = X_test.reshape(-1, 784)

    # Create TensorDatasets
    train_dataset = TensorDataset(
        torch.from_numpy(X_train),
        torch.from_numpy(y_train)
    )
    test_dataset = TensorDataset(
        torch.from_numpy(X_test),
        torch.from_numpy(y_test)
    )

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

    return train_loader, test_loader


def _get_mnist_torchvision(
    data_dir: str,
    batch_size: int,
    num_workers: int,
    flatten: bool,
) -> tuple[DataLoader, DataLoader]:
    """Load MNIST via torchvision (standard approach)."""
    # Transform: normalize to [-1, 1] and optionally flatten
    transform_list = [
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,)),  # Maps [0,1] to [-1,1]
    ]

    if flatten:
        transform_list.append(transforms.Lambda(lambda x: x.view(-1)))

    transform = transforms.Compose(transform_list)

    # Download and load datasets
    train_dataset = datasets.MNIST(
        root=data_dir,
        train=True,
        download=True,
        transform=transform,
    )

    test_dataset = datasets.MNIST(
        root=data_dir,
        train=False,
        download=True,
        transform=transform,
    )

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

    return train_loader, test_loader


def get_data_stats():
    """Print dataset statistics for verification."""
    train_loader, test_loader = get_mnist_loaders(batch_size=1)
    print(f"Training samples: {len(train_loader.dataset)}")
    print(f"Test samples: {len(test_loader.dataset)}")

    # Get a sample
    x, y = next(iter(train_loader))
    print(f"Sample shape: {x.shape}")
    print(f"Sample label: {y.item()}")
    print(f"Value range: [{x.min():.2f}, {x.max():.2f}]")


if __name__ == "__main__":
    get_data_stats()
