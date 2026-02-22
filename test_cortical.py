"""
Quick test of cortical column implementation and comparison to baseline.
"""
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
import time

from models import BaselineMLP, CorticalColumnModel, CorticalColumnTrainer
from data import get_mnist_loaders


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


@torch.no_grad()
def evaluate_with_column_dropout(model, test_loader, device, keep_ratio=0.5):
    """Evaluate with random column dropout (tests robustness)."""
    model.eval()
    correct = 0
    total = 0

    n_columns = len(model.columns)
    n_keep = int(n_columns * keep_ratio)

    for data, target in test_loader:
        data, target = data.to(device), target.to(device)

        # Randomly select subset of columns
        indices = torch.randperm(n_columns)[:n_keep].tolist()
        output = model.forward_subset(data, indices)

        _, predicted = output.max(1)
        total += target.size(0)
        correct += predicted.eq(target).sum().item()

    return 100. * correct / total


def train_baseline(model, train_loader, test_loader, num_epochs=10, lr=0.001, device='cpu'):
    """Train baseline MLP."""
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    print(f"\n{'='*60}")
    print(f"Training BASELINE (single network)")
    print(f"{'='*60}")

    for epoch in range(num_epochs):
        model.train()
        epoch_loss = 0
        epoch_correct = 0
        epoch_total = 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs}")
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

        test_acc = evaluate(model, test_loader, device)
        print(f"Epoch {epoch+1}: train_acc={100*epoch_correct/epoch_total:.2f}%, test_acc={test_acc:.2f}%")

    return model


def train_cortical_e2e(model, train_loader, test_loader, num_epochs=10, lr=0.001, device='cpu'):
    """Train cortical columns end-to-end."""
    model = model.to(device)
    trainer = CorticalColumnTrainer(model, lr=lr)
    criterion = nn.CrossEntropyLoss()

    print(f"\n{'='*60}")
    print(f"Training CORTICAL COLUMNS (end-to-end)")
    print(f"{'='*60}")

    for epoch in range(num_epochs):
        model.train()
        epoch_loss = 0
        epoch_correct = 0
        epoch_total = 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs}")
        for data, target in pbar:
            data, target = data.to(device), target.to(device)

            result = trainer.train_e2e_step(data, target, criterion)

            epoch_loss += result["loss"]
            epoch_total += target.size(0)
            epoch_correct += int(result["accuracy"] * target.size(0))

            pbar.set_postfix({"loss": f"{result['loss']:.4f}"})

        test_acc = evaluate(model, test_loader, device)
        print(f"Epoch {epoch+1}: train_acc={100*epoch_correct/epoch_total:.2f}%, test_acc={test_acc:.2f}%")

    return model


def train_cortical_local(model, train_loader, test_loader, num_epochs=10, lr=0.001, device='cpu'):
    """Train cortical columns locally (each column independently)."""
    model = model.to(device)
    trainer = CorticalColumnTrainer(model, lr=lr)
    criterion = nn.CrossEntropyLoss()

    print(f"\n{'='*60}")
    print(f"Training CORTICAL COLUMNS (local - each column independently)")
    print(f"{'='*60}")

    for epoch in range(num_epochs):
        model.train()
        epoch_loss = 0
        epoch_correct = 0
        epoch_total = 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs}")
        for data, target in pbar:
            data, target = data.to(device), target.to(device)

            result = trainer.train_local_step(data, target, criterion)

            epoch_loss += result["mean_loss"]
            epoch_total += target.size(0)
            epoch_correct += int(result["ensemble_accuracy"] * target.size(0))

            pbar.set_postfix({"loss": f"{result['mean_loss']:.4f}"})

        test_acc = evaluate(model, test_loader, device)
        print(f"Epoch {epoch+1}: train_acc={100*epoch_correct/epoch_total:.2f}%, test_acc={test_acc:.2f}%")

    return model


def main():
    if torch.cuda.is_available():
        device = 'cuda'
    elif torch.backends.mps.is_available():
        device = 'mps'
    else:
        device = 'cpu'
    print(f"Device: {device}")

    train_loader, test_loader = get_mnist_loaders(batch_size=128, flatten=True)

    # Parameter math:
    # Baseline: 784->128->128->128->10 (3 hidden layers)
    # = 784*128 + 128*128 + 128*128 + 128*10
    # = 100,352 + 16,384 + 16,384 + 1,280 = 134,400 params (plus biases)

    # For cortical columns with matched params:
    # Want: N * (784*H + H*10) ≈ 134,000
    # With N=30: 784*H + 10*H = 134,000/30 = 4,467
    # H ≈ 5.6 -> use H=6
    # Check: 30 * (784*6 + 6*10 + 6 + 10) = 30 * (4704 + 60 + 16) = 30 * 4780 = 143,400

    print("\n" + "="*60)
    print("PARAMETER COMPARISON")
    print("="*60)

    # Create models
    baseline = BaselineMLP(input_dim=784, hidden_dim=128, num_classes=10, num_layers=3)
    cortical_matched = CorticalColumnModel(num_columns=30, input_dim=784, hidden_dim=4, num_classes=10)
    cortical_bigger = CorticalColumnModel(num_columns=30, input_dim=784, hidden_dim=32, num_classes=10)

    print(f"Baseline params: {count_params(baseline):,}")
    print(f"Cortical (matched, H=4): {count_params(cortical_matched):,}")
    print(f"Cortical (bigger, H=32): {count_params(cortical_bigger):,}")
    print(f"  Per column: {cortical_bigger.count_params_per_column():,}")

    # Run experiments
    print("\n" + "="*60)
    print("EXPERIMENT 1: Baseline vs Cortical (matched params)")
    print("="*60)

    # Train baseline
    baseline = BaselineMLP(input_dim=784, hidden_dim=128, num_classes=10, num_layers=3)
    baseline = train_baseline(baseline, train_loader, test_loader, num_epochs=10, device=device)
    baseline_acc = evaluate(baseline, test_loader, device)

    # Train cortical (end-to-end)
    cortical_e2e = CorticalColumnModel(num_columns=30, input_dim=784, hidden_dim=4, num_classes=10)
    cortical_e2e = train_cortical_e2e(cortical_e2e, train_loader, test_loader, num_epochs=10, device=device)
    cortical_e2e_acc = evaluate(cortical_e2e, test_loader, device)

    # Train cortical (local)
    cortical_local = CorticalColumnModel(num_columns=30, input_dim=784, hidden_dim=4, num_classes=10)
    cortical_local = train_cortical_local(cortical_local, train_loader, test_loader, num_epochs=10, device=device)
    cortical_local_acc = evaluate(cortical_local, test_loader, device)

    print("\n" + "="*60)
    print("EXPERIMENT 2: Robustness Test (drop 50% of columns)")
    print("="*60)

    robustness_acc = evaluate_with_column_dropout(cortical_local, test_loader, device, keep_ratio=0.5)
    print(f"Cortical (local) with 50% columns: {robustness_acc:.2f}%")
    print(f"Original: {cortical_local_acc:.2f}%")
    print(f"Retained: {robustness_acc/cortical_local_acc*100:.1f}% of accuracy")

    print("\n" + "="*60)
    print("RESULTS SUMMARY")
    print("="*60)
    print(f"Baseline (single network):     {baseline_acc:.2f}%")
    print(f"Cortical E2E (matched params): {cortical_e2e_acc:.2f}%")
    print(f"Cortical Local (matched):      {cortical_local_acc:.2f}%")
    print(f"Cortical 50% dropped:          {robustness_acc:.2f}%")


if __name__ == "__main__":
    main()
