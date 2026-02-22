"""
Training loops for all model architectures.

Supports:
- Baseline: Standard end-to-end training
- Parallel: Two-phase training (blocks locally, then combine)
- Grid: Two-phase training (blocks locally, then combine)
"""
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
from typing import Dict, Any, Optional
import time

from models.baseline import BaselineMLP, BaselineMLPDeep
from models.parallel import ParallelBranches, ParallelBranchesTrainer
from models.grid import GridNetwork, GridNetworkTrainer
from models.transformer import TransformerEncoder, LocalTransformer, LocalTransformerTrainer


def train_baseline(
    model: BaselineMLP,
    train_loader: DataLoader,
    test_loader: DataLoader,
    num_epochs: int = 20,
    lr: float = 0.001,
    device: str = "cpu",
    log_interval: int = 100,
) -> Dict[str, Any]:
    """
    Train baseline MLP with standard end-to-end backpropagation.

    Args:
        model: The baseline model
        train_loader: Training data loader
        test_loader: Test data loader
        num_epochs: Number of training epochs
        lr: Learning rate
        device: Device to train on
        log_interval: How often to log progress

    Returns:
        Dictionary with training history
    """
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    history = {
        "train_loss": [],
        "train_acc": [],
        "test_acc": [],
        "gradient_norms": [],
        "epoch_times": [],
    }

    print(f"\n{'='*60}")
    print(f"Training BASELINE model")
    print(f"{'='*60}")

    for epoch in range(num_epochs):
        model.train()
        epoch_start = time.time()
        epoch_loss = 0
        epoch_correct = 0
        epoch_total = 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs}")
        for batch_idx, (data, target) in enumerate(pbar):
            data, target = data.to(device), target.to(device)

            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()

            # Track gradient norm
            grad_norm = model.get_gradient_norm()

            optimizer.step()

            epoch_loss += loss.item()
            _, predicted = output.max(1)
            epoch_total += target.size(0)
            epoch_correct += predicted.eq(target).sum().item()

            pbar.set_postfix({
                "loss": f"{loss.item():.4f}",
                "acc": f"{100.*epoch_correct/epoch_total:.2f}%",
                "grad": f"{grad_norm:.4f}",
            })

        epoch_time = time.time() - epoch_start

        # Evaluate on test set
        test_acc = evaluate(model, test_loader, device)

        history["train_loss"].append(epoch_loss / len(train_loader))
        history["train_acc"].append(100. * epoch_correct / epoch_total)
        history["test_acc"].append(test_acc)
        history["gradient_norms"].append(grad_norm)
        history["epoch_times"].append(epoch_time)

        print(f"Epoch {epoch+1}: train_loss={history['train_loss'][-1]:.4f}, "
              f"train_acc={history['train_acc'][-1]:.2f}%, "
              f"test_acc={test_acc:.2f}%, "
              f"time={epoch_time:.2f}s")

    return history


def train_parallel(
    model: ParallelBranches,
    train_loader: DataLoader,
    test_loader: DataLoader,
    num_epochs_blocks: int = 10,
    num_epochs_combine: int = 10,
    lr: float = 0.001,
    device: str = "cpu",
) -> Dict[str, Any]:
    """
    Train ParallelBranches with two-phase training.

    Phase 1: Train blocks locally (each with own classifier head)
    Phase 2: Freeze blocks, train combine layer

    Args:
        model: The parallel branches model
        train_loader: Training data loader
        test_loader: Test data loader
        num_epochs_blocks: Epochs for local block training
        num_epochs_combine: Epochs for combine layer training
        lr: Learning rate
        device: Device to train on

    Returns:
        Dictionary with training history
    """
    model = model.to(device)
    trainer = ParallelBranchesTrainer(model, lr=lr)
    criterion = nn.CrossEntropyLoss()

    history = {
        "phase1_loss": [],
        "phase1_block_losses": [],
        "phase2_loss": [],
        "phase2_acc": [],
        "test_acc_phase1": [],
        "test_acc_phase2": [],
        "gradient_norms": [],
    }

    # ==================== PHASE 1: Train Blocks Locally ====================
    print(f"\n{'='*60}")
    print(f"PHASE 1: Training blocks LOCALLY (Parallel Branches)")
    print(f"{'='*60}")

    for epoch in range(num_epochs_blocks):
        model.train()
        epoch_loss = 0
        all_block_losses = []
        all_grad_norms = []

        pbar = tqdm(train_loader, desc=f"Phase 1 - Epoch {epoch+1}/{num_epochs_blocks}")
        for data, target in pbar:
            data, target = data.to(device), target.to(device)

            result = trainer.train_blocks_step(data, target, criterion)

            epoch_loss += result["total_loss"]
            all_block_losses.append(result["individual_losses"])
            all_grad_norms.append(result["gradient_norms"])

            pbar.set_postfix({
                "loss": f"{result['total_loss']:.4f}",
            })

        # Test accuracy using only local heads (average of all blocks)
        test_acc_local = evaluate_parallel_local(model, test_loader, device)

        history["phase1_loss"].append(epoch_loss / len(train_loader))
        history["phase1_block_losses"].append(all_block_losses[-1])
        history["test_acc_phase1"].append(test_acc_local)
        history["gradient_norms"].append(all_grad_norms[-1])

        print(f"Phase 1 Epoch {epoch+1}: loss={history['phase1_loss'][-1]:.4f}, "
              f"local_test_acc={test_acc_local:.2f}%")

    # ==================== PHASE 2: Train Combine Layer ====================
    print(f"\n{'='*60}")
    print(f"PHASE 2: Training COMBINE layer (blocks frozen)")
    print(f"{'='*60}")

    trainer.freeze_blocks()

    for epoch in range(num_epochs_combine):
        model.train()
        epoch_loss = 0
        epoch_acc = 0

        pbar = tqdm(train_loader, desc=f"Phase 2 - Epoch {epoch+1}/{num_epochs_combine}")
        for data, target in pbar:
            data, target = data.to(device), target.to(device)

            result = trainer.train_combine_step(data, target, criterion)

            epoch_loss += result["loss"]
            epoch_acc += result["accuracy"]

            pbar.set_postfix({
                "loss": f"{result['loss']:.4f}",
                "acc": f"{100.*result['accuracy']:.2f}%",
            })

        # Test accuracy using full model
        test_acc = evaluate(model, test_loader, device)

        history["phase2_loss"].append(epoch_loss / len(train_loader))
        history["phase2_acc"].append(100. * epoch_acc / len(train_loader))
        history["test_acc_phase2"].append(test_acc)

        print(f"Phase 2 Epoch {epoch+1}: loss={history['phase2_loss'][-1]:.4f}, "
              f"train_acc={history['phase2_acc'][-1]:.2f}%, "
              f"test_acc={test_acc:.2f}%")

    return history


def train_grid(
    model: GridNetwork,
    train_loader: DataLoader,
    test_loader: DataLoader,
    num_epochs_blocks: int = 10,
    num_epochs_combine: int = 10,
    lr: float = 0.001,
    device: str = "cpu",
) -> Dict[str, Any]:
    """
    Train GridNetwork with two-phase training.

    Phase 1: Train all blocks locally
    Phase 2: Freeze blocks, train combine layer

    Args:
        model: The grid network model
        train_loader: Training data loader
        test_loader: Test data loader
        num_epochs_blocks: Epochs for local block training
        num_epochs_combine: Epochs for combine layer training
        lr: Learning rate
        device: Device to train on

    Returns:
        Dictionary with training history
    """
    model = model.to(device)
    trainer = GridNetworkTrainer(model, lr=lr)
    criterion = nn.CrossEntropyLoss()

    history = {
        "phase1_loss": [],
        "phase1_row1_losses": [],
        "phase1_row2_losses": [],
        "phase2_loss": [],
        "phase2_acc": [],
        "test_acc_phase1": [],
        "test_acc_phase2": [],
        "gradient_norms": [],
    }

    # ==================== PHASE 1: Train Blocks Locally ====================
    print(f"\n{'='*60}")
    print(f"PHASE 1: Training blocks LOCALLY (Grid Network)")
    print(f"{'='*60}")

    for epoch in range(num_epochs_blocks):
        model.train()
        epoch_loss = 0
        all_row1_losses = []
        all_row2_losses = []
        all_grad_norms = []

        pbar = tqdm(train_loader, desc=f"Phase 1 - Epoch {epoch+1}/{num_epochs_blocks}")
        for data, target in pbar:
            data, target = data.to(device), target.to(device)

            result = trainer.train_blocks_step(data, target, criterion)

            epoch_loss += result["total_loss"]
            all_row1_losses.append(result["row1_losses"])
            all_row2_losses.append(result["row2_losses"])
            all_grad_norms.append(result["gradient_norms"])

            pbar.set_postfix({
                "loss": f"{result['total_loss']:.4f}",
            })

        # Test accuracy using local heads
        test_acc_local = evaluate_grid_local(model, test_loader, device)

        history["phase1_loss"].append(epoch_loss / len(train_loader))
        history["phase1_row1_losses"].append(all_row1_losses[-1])
        history["phase1_row2_losses"].append(all_row2_losses[-1])
        history["test_acc_phase1"].append(test_acc_local)
        history["gradient_norms"].append(all_grad_norms[-1])

        print(f"Phase 1 Epoch {epoch+1}: loss={history['phase1_loss'][-1]:.4f}, "
              f"local_test_acc={test_acc_local:.2f}%")

    # ==================== PHASE 2: Train Combine Layer ====================
    print(f"\n{'='*60}")
    print(f"PHASE 2: Training COMBINE layer (blocks frozen)")
    print(f"{'='*60}")

    trainer.freeze_blocks()

    for epoch in range(num_epochs_combine):
        model.train()
        epoch_loss = 0
        epoch_acc = 0

        pbar = tqdm(train_loader, desc=f"Phase 2 - Epoch {epoch+1}/{num_epochs_combine}")
        for data, target in pbar:
            data, target = data.to(device), target.to(device)

            result = trainer.train_combine_step(data, target, criterion)

            epoch_loss += result["loss"]
            epoch_acc += result["accuracy"]

            pbar.set_postfix({
                "loss": f"{result['loss']:.4f}",
                "acc": f"{100.*result['accuracy']:.2f}%",
            })

        # Test accuracy using full model
        test_acc = evaluate(model, test_loader, device)

        history["phase2_loss"].append(epoch_loss / len(train_loader))
        history["phase2_acc"].append(100. * epoch_acc / len(train_loader))
        history["test_acc_phase2"].append(test_acc)

        print(f"Phase 2 Epoch {epoch+1}: loss={history['phase2_loss'][-1]:.4f}, "
              f"train_acc={history['phase2_acc'][-1]:.2f}%, "
              f"test_acc={test_acc:.2f}%")

    return history


@torch.no_grad()
def evaluate(model: nn.Module, test_loader: DataLoader, device: str = "cpu") -> float:
    """Evaluate model accuracy on test set."""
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
def evaluate_parallel_local(
    model: ParallelBranches,
    test_loader: DataLoader,
    device: str = "cpu"
) -> float:
    """Evaluate using average of local head predictions."""
    model.eval()
    correct = 0
    total = 0

    for data, target in test_loader:
        data, target = data.to(device), target.to(device)

        # Get predictions from each block's local head
        block_preds = []
        for block in model.blocks:
            _, logits = block(data, return_features=True)
            pred = logits.argmax(dim=1)
            block_preds.append(pred)

        # Voting: use most common prediction (mode equivalent)
        stacked = torch.stack(block_preds, dim=0)  # (num_blocks, batch)
        # Count votes for each class
        batch_size = stacked.size(1)
        final_pred = []
        for b in range(batch_size):
            votes = stacked[:, b].cpu().numpy()
            # Get most common element
            from collections import Counter
            most_common = Counter(votes).most_common(1)[0][0]
            final_pred.append(most_common)
        final_pred = torch.tensor(final_pred, device=device)

        total += target.size(0)
        correct += final_pred.eq(target).sum().item()

    return 100. * correct / total


@torch.no_grad()
def evaluate_grid_local(
    model: GridNetwork,
    test_loader: DataLoader,
    device: str = "cpu"
) -> float:
    """Evaluate using average of local head predictions from all blocks."""
    model.eval()
    correct = 0
    total = 0
    from collections import Counter

    for data, target in test_loader:
        data, target = data.to(device), target.to(device)

        # Row 1 predictions
        row1_preds = []
        row1_outputs = []
        for block in model.row1_blocks:
            feat, logits = block(data, return_features=True)
            row1_outputs.append(feat)
            row1_preds.append(logits.argmax(dim=1))

        # Mix for Row 2
        row2_inputs = model.mixing(row1_outputs)

        # Row 2 predictions
        row2_preds = []
        for block, inp in zip(model.row2_blocks, row2_inputs):
            _, logits = block(inp, return_features=True)
            row2_preds.append(logits.argmax(dim=1))

        # Voting from all blocks
        all_preds = row1_preds + row2_preds
        stacked = torch.stack(all_preds, dim=0)  # (num_blocks, batch)
        batch_size = stacked.size(1)
        final_pred = []
        for b in range(batch_size):
            votes = stacked[:, b].cpu().numpy()
            most_common = Counter(votes).most_common(1)[0][0]
            final_pred.append(most_common)
        final_pred = torch.tensor(final_pred, device=device)

        total += target.size(0)
        correct += final_pred.eq(target).sum().item()

    return 100. * correct / total


# ==================== TRANSFORMER TRAINING ====================


def train_transformer_baseline(
    model,
    train_loader: DataLoader,
    test_loader: DataLoader,
    num_epochs: int = 20,
    lr: float = 0.001,
    device: str = "cpu",
) -> Dict[str, Any]:
    """Train transformer encoder with standard end-to-end backpropagation."""
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    criterion = nn.CrossEntropyLoss()

    history = {
        "train_loss": [],
        "train_acc": [],
        "test_acc": [],
        "gradient_norms": [],
    }

    print(f"\n{'='*60}")
    print(f"Training TRANSFORMER (end-to-end)")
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

            grad_norm = model.get_gradient_norm()
            optimizer.step()

            epoch_loss += loss.item()
            _, predicted = output.max(1)
            epoch_total += target.size(0)
            epoch_correct += predicted.eq(target).sum().item()

            pbar.set_postfix({
                "loss": f"{loss.item():.4f}",
                "acc": f"{100.*epoch_correct/epoch_total:.2f}%",
            })

        test_acc = evaluate(model, test_loader, device)

        history["train_loss"].append(epoch_loss / len(train_loader))
        history["train_acc"].append(100. * epoch_correct / epoch_total)
        history["test_acc"].append(test_acc)
        history["gradient_norms"].append(grad_norm)

        print(f"Epoch {epoch+1}: loss={history['train_loss'][-1]:.4f}, "
              f"train_acc={history['train_acc'][-1]:.2f}%, "
              f"test_acc={test_acc:.2f}%")

    return history


def train_transformer_local(
    model,
    train_loader: DataLoader,
    test_loader: DataLoader,
    num_epochs_blocks: int = 10,
    num_epochs_combine: int = 10,
    lr: float = 0.001,
    device: str = "cpu",
) -> Dict[str, Any]:
    """Train LocalTransformer with two-phase training."""
    model = model.to(device)
    trainer = LocalTransformerTrainer(model, lr=lr)
    criterion = nn.CrossEntropyLoss()

    history = {
        "phase1_loss": [],
        "phase1_block_losses": [],
        "phase2_loss": [],
        "phase2_acc": [],
        "test_acc_phase1": [],
        "test_acc_phase2": [],
    }

    # Phase 1: Train blocks locally
    print(f"\n{'='*60}")
    print(f"PHASE 1: Training transformer blocks LOCALLY")
    print(f"{'='*60}")

    for epoch in range(num_epochs_blocks):
        model.train()
        epoch_loss = 0
        all_block_losses = []
        all_block_accs = []

        pbar = tqdm(train_loader, desc=f"Phase 1 - Epoch {epoch+1}/{num_epochs_blocks}")
        for data, target in pbar:
            data, target = data.to(device), target.to(device)

            result = trainer.train_blocks_step(data, target, criterion)

            epoch_loss += result["total_loss"]
            all_block_losses.append(result["individual_losses"])
            all_block_accs.append(result["individual_accs"])

            pbar.set_postfix({"loss": f"{result['total_loss']:.4f}"})

        # Evaluate using local heads (voting)
        test_acc_local = evaluate_transformer_local(model, test_loader, device)

        history["phase1_loss"].append(epoch_loss / len(train_loader))
        history["phase1_block_losses"].append(all_block_losses[-1])
        history["test_acc_phase1"].append(test_acc_local)

        print(f"Phase 1 Epoch {epoch+1}: loss={history['phase1_loss'][-1]:.4f}, "
              f"local_test_acc={test_acc_local:.2f}%")

    # Phase 2: Train combine layer
    print(f"\n{'='*60}")
    print(f"PHASE 2: Training COMBINE layer (blocks frozen)")
    print(f"{'='*60}")

    trainer.freeze_blocks()

    for epoch in range(num_epochs_combine):
        model.train()
        epoch_loss = 0
        epoch_acc = 0

        pbar = tqdm(train_loader, desc=f"Phase 2 - Epoch {epoch+1}/{num_epochs_combine}")
        for data, target in pbar:
            data, target = data.to(device), target.to(device)

            result = trainer.train_combine_step(data, target, criterion)

            epoch_loss += result["loss"]
            epoch_acc += result["accuracy"]

            pbar.set_postfix({
                "loss": f"{result['loss']:.4f}",
                "acc": f"{100.*result['accuracy']:.2f}%",
            })

        test_acc = evaluate(model, test_loader, device)

        history["phase2_loss"].append(epoch_loss / len(train_loader))
        history["phase2_acc"].append(100. * epoch_acc / len(train_loader))
        history["test_acc_phase2"].append(test_acc)

        print(f"Phase 2 Epoch {epoch+1}: loss={history['phase2_loss'][-1]:.4f}, "
              f"train_acc={history['phase2_acc'][-1]:.2f}%, "
              f"test_acc={test_acc:.2f}%")

    return history


@torch.no_grad()
def evaluate_transformer_local(model, test_loader: DataLoader, device: str = "cpu") -> float:
    """Evaluate transformer using voting of local heads."""
    model.eval()
    correct = 0
    total = 0
    from collections import Counter

    for data, target in test_loader:
        data, target = data.to(device), target.to(device)

        # Embed input
        embedded = model.embed_input(data)

        # Get predictions from each block's local head
        all_preds = []
        x = embedded
        for block in model.blocks:
            _, logits, _ = block(x, return_local_logits=True, return_features=True)
            all_preds.append(logits.argmax(dim=1))
            x = block(x)  # Continue to next block

        # Voting
        stacked = torch.stack(all_preds, dim=0)
        batch_size = stacked.size(1)
        final_pred = []
        for b in range(batch_size):
            votes = stacked[:, b].cpu().numpy()
            most_common = Counter(votes).most_common(1)[0][0]
            final_pred.append(most_common)
        final_pred = torch.tensor(final_pred, device=device)

        total += target.size(0)
        correct += final_pred.eq(target).sum().item()

    return 100. * correct / total


def train_parallel_transformer(
    model,
    train_loader: DataLoader,
    test_loader: DataLoader,
    num_epochs_branches: int = 10,
    num_epochs_combine: int = 10,
    lr: float = 0.001,
    device: str = "cpu",
) -> Dict[str, Any]:
    """
    Train ParallelTransformer with two-phase training.

    Phase 1: Train each branch locally (all see same embedded input)
    Phase 2: Freeze branches, train combine layer

    This is the transformer equivalent of our successful parallel MLP approach.
    """
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()

    # Separate optimizers for each branch + embedding
    branch_params = [{'params': branch.parameters()} for branch in model.branches]
    branch_params.append({'params': model.patch_embed.parameters()})
    branch_params.append({'params': [model.pos_embed]})

    branch_optimizer = torch.optim.AdamW(branch_params, lr=lr, weight_decay=0.01)
    combine_optimizer = torch.optim.AdamW(model.combine.parameters(), lr=lr, weight_decay=0.01)

    history = {
        "phase1_loss": [],
        "phase1_branch_losses": [],
        "phase2_loss": [],
        "phase2_acc": [],
        "test_acc_phase1": [],
        "test_acc_phase2": [],
    }

    # ==================== PHASE 1: Train Branches Locally ====================
    print(f"\n{'='*60}")
    print(f"PHASE 1: Training transformer branches LOCALLY (parallel)")
    print(f"{'='*60}")

    for epoch in range(num_epochs_branches):
        model.train()
        epoch_loss = 0
        all_branch_losses = []

        pbar = tqdm(train_loader, desc=f"Phase 1 - Epoch {epoch+1}/{num_epochs_branches}")
        for data, target in pbar:
            data, target = data.to(device), target.to(device)

            branch_optimizer.zero_grad()

            # Each branch computes its own loss
            branch_losses = []
            total_loss = 0
            for idx in range(model.num_branches):
                logits = model.forward_branch(data, idx)
                loss = criterion(logits, target)
                branch_losses.append(loss.item())
                total_loss += loss

            # Average loss and backward
            avg_loss = total_loss / model.num_branches
            avg_loss.backward()
            branch_optimizer.step()

            epoch_loss += avg_loss.item()
            all_branch_losses.append(branch_losses)

            pbar.set_postfix({"loss": f"{avg_loss.item():.4f}"})

        # Evaluate using branch voting (combine layer not trained yet)
        test_acc = evaluate_parallel_transformer_local(model, test_loader, device)

        history["phase1_loss"].append(epoch_loss / len(train_loader))
        history["phase1_branch_losses"].append(all_branch_losses[-1])
        history["test_acc_phase1"].append(test_acc)

        print(f"Phase 1 Epoch {epoch+1}: loss={history['phase1_loss'][-1]:.4f}, "
              f"test_acc={test_acc:.2f}%")

    # ==================== PHASE 2: Train Combine Layer ====================
    print(f"\n{'='*60}")
    print(f"PHASE 2: Training COMBINE layer (branches frozen)")
    print(f"{'='*60}")

    model.freeze_branches()

    for epoch in range(num_epochs_combine):
        model.train()
        epoch_loss = 0
        epoch_correct = 0
        epoch_total = 0

        pbar = tqdm(train_loader, desc=f"Phase 2 - Epoch {epoch+1}/{num_epochs_combine}")
        for data, target in pbar:
            data, target = data.to(device), target.to(device)

            combine_optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            combine_optimizer.step()

            epoch_loss += loss.item()
            _, predicted = output.max(1)
            epoch_total += target.size(0)
            epoch_correct += predicted.eq(target).sum().item()

            pbar.set_postfix({
                "loss": f"{loss.item():.4f}",
                "acc": f"{100.*epoch_correct/epoch_total:.2f}%",
            })

        test_acc = evaluate(model, test_loader, device)

        history["phase2_loss"].append(epoch_loss / len(train_loader))
        history["phase2_acc"].append(100. * epoch_correct / epoch_total)
        history["test_acc_phase2"].append(test_acc)

        print(f"Phase 2 Epoch {epoch+1}: loss={history['phase2_loss'][-1]:.4f}, "
              f"train_acc={history['phase2_acc'][-1]:.2f}%, "
              f"test_acc={test_acc:.2f}%")

    return history


@torch.no_grad()
def evaluate_parallel_transformer_local(model, test_loader: DataLoader, device: str = "cpu") -> float:
    """Evaluate parallel transformer using voting of branch heads."""
    model.eval()
    correct = 0
    total = 0
    from collections import Counter

    for data, target in test_loader:
        data, target = data.to(device), target.to(device)

        # Get predictions from each branch's head
        all_preds = []
        for idx in range(model.num_branches):
            logits = model.forward_branch(data, idx)
            all_preds.append(logits.argmax(dim=1))

        # Voting
        stacked = torch.stack(all_preds, dim=0)
        batch_size = stacked.size(1)
        final_pred = []
        for b in range(batch_size):
            votes = stacked[:, b].cpu().numpy()
            most_common = Counter(votes).most_common(1)[0][0]
            final_pred.append(most_common)
        final_pred = torch.tensor(final_pred, device=device)

        total += target.size(0)
        correct += final_pred.eq(target).sum().item()

    return 100. * correct / total
