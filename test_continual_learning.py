"""
Continual learning test: MNIST → Fashion-MNIST

Tests if cortical columns can learn new tasks without forgetting old ones:
1. Train on MNIST
2. Freeze all columns
3. Add new columns for Fashion-MNIST
4. Train only new columns on Fashion-MNIST
5. Test both tasks
"""
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
import time

from models import CorticalColumnModel, CorticalColumnTrainer
from data import get_mnist_loaders
from data_fashion import get_fashion_mnist_loaders


def count_params(model):
    """Count model parameters."""
    return sum(p.numel() for p in model.parameters())


@torch.no_grad()
def evaluate(model, test_loader, device):
    """Evaluate model accuracy."""
    model.eval()
    correct = 0
    total = 0

    for data, target in test_loader:
        data, target = data.to(device), target.to(device)
        output = model(data)
        _, predicted = output.max(1)
        total += target.size(0)
        correct += predicted.eq(target).sum().item()

    return 100. * correct / total


def train_epochs(model, train_loader, num_epochs, lr, device, desc="Training"):
    """Train model for multiple epochs."""
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(num_epochs):
        model.train()
        epoch_loss = 0
        epoch_correct = 0
        epoch_total = 0

        pbar = tqdm(train_loader, desc=f"{desc} Epoch {epoch+1}/{num_epochs}")
        for data, target in pbar:
            data, target = data.to(device), target.to(device)

            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            _, predicted = output.max(1)
            epoch_total += target.size(0)
            epoch_correct += predicted.eq(target).sum().item()

            pbar.set_postfix({"loss": f"{loss.item():.4f}"})

        train_acc = 100 * epoch_correct / epoch_total
        print(f"  Epoch {epoch+1}: train_acc={train_acc:.2f}%")

    return model


def main():
    if torch.cuda.is_available():
        device = 'cuda'
    elif torch.backends.mps.is_available():
        device = 'mps'
    else:
        device = 'cpu'
    print(f"Device: {device}")

    # Load datasets
    print("\nLoading datasets...")
    mnist_train, mnist_test = get_mnist_loaders(batch_size=128, flatten=True)
    fashion_train, fashion_test = get_fashion_mnist_loaders(batch_size=128, flatten=True)

    # Phase 1: Train on MNIST
    print("\n" + "="*60)
    print("PHASE 1: Train on MNIST (20 columns)")
    print("="*60)

    model = CorticalColumnModel(
        num_columns=20,
        input_dim=784,
        hidden_dim=16,
        num_classes=10
    )
    print(f"Initial params: {count_params(model):,}")
    print(f"Columns: {model.num_columns}")

    model = train_epochs(model, mnist_train, num_epochs=5, lr=0.001, device=device, desc="MNIST")

    mnist_acc_before = evaluate(model, mnist_test, device)
    print(f"\nMNIST accuracy after training: {mnist_acc_before:.2f}%")

    # Phase 2: Freeze old columns, add new ones for Fashion-MNIST
    print("\n" + "="*60)
    print("PHASE 2: Add 20 new columns for Fashion-MNIST")
    print("="*60)

    # Freeze all existing columns
    model.freeze_all_columns()
    print("Froze all existing columns")

    # Add new columns
    start_idx = model.add_columns(20)
    print(f"Added 20 new columns (indices {start_idx}-{len(model.columns)-1})")
    print(f"Total columns: {model.num_columns}")
    print(f"Total params: {count_params(model):,}")

    # Verify old columns are frozen, new ones are trainable
    old_frozen = all(not p.requires_grad for i, col in enumerate(model.columns[:start_idx]) for p in col.parameters())
    new_trainable = all(p.requires_grad for i, col in enumerate(model.columns[start_idx:]) for p in col.parameters())
    print(f"Old columns frozen: {old_frozen}")
    print(f"New columns trainable: {new_trainable}")

    # Create optimizer for only new columns
    new_params = []
    for i in range(start_idx, len(model.columns)):
        new_params.extend(model.columns[i].parameters())
    optimizer = torch.optim.Adam(new_params, lr=0.001)
    criterion = nn.CrossEntropyLoss()

    print("\nTraining new columns on Fashion-MNIST...")
    for epoch in range(5):
        model.train()
        epoch_loss = 0
        epoch_correct = 0
        epoch_total = 0

        pbar = tqdm(fashion_train, desc=f"Fashion-MNIST Epoch {epoch+1}/5")
        for data, target in pbar:
            data, target = data.to(device), target.to(device)

            optimizer.zero_grad()
            output = model(data)  # Uses all columns (frozen + new)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            _, predicted = output.max(1)
            epoch_total += target.size(0)
            epoch_correct += predicted.eq(target).sum().item()

            pbar.set_postfix({"loss": f"{loss.item():.4f}"})

        train_acc = 100 * epoch_correct / epoch_total
        print(f"  Epoch {epoch+1}: train_acc={train_acc:.2f}%")

    # Phase 3: Evaluate both tasks
    print("\n" + "="*60)
    print("PHASE 3: Evaluate both tasks")
    print("="*60)

    mnist_acc_after = evaluate(model, mnist_test, device)
    fashion_acc = evaluate(model, fashion_test, device)

    print(f"\nRESULTS:")
    print(f"  MNIST accuracy:          {mnist_acc_before:.2f}% → {mnist_acc_after:.2f}%")
    print(f"  Fashion-MNIST accuracy:  {fashion_acc:.2f}%")
    print(f"  Forgetting:              {mnist_acc_before - mnist_acc_after:.2f}%")

    if mnist_acc_after >= mnist_acc_before * 0.95:
        print("\n✓ SUCCESS: Minimal forgetting! (<5% drop)")
    elif mnist_acc_after >= mnist_acc_before * 0.9:
        print("\n~ ACCEPTABLE: Moderate forgetting (<10% drop)")
    else:
        print("\n✗ FAILURE: Significant forgetting (>10% drop)")

    # Also test using only old columns for MNIST
    print("\n--- Testing with original columns only ---")
    old_indices = list(range(start_idx))
    with torch.no_grad():
        correct = 0
        total = 0
        for data, target in mnist_test:
            data, target = data.to(device), target.to(device)
            output = model.forward_subset(data, old_indices)
            _, predicted = output.max(1)
            total += target.size(0)
            correct += predicted.eq(target).sum().item()
    old_only_acc = 100. * correct / total
    print(f"MNIST using only old (frozen) columns: {old_only_acc:.2f}%")


if __name__ == "__main__":
    main()
