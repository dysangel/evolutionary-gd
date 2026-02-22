"""
Evaluation and visualization utilities.
"""
import torch
import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from torch.utils.data import DataLoader
from typing import Dict, Any, Optional


def plot_training_history(history: Dict[str, Any], model_name: str, save_path: Optional[str] = None):
    """Plot training history for a model."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    # Loss plot
    ax1 = axes[0]
    if "train_loss" in history:
        ax1.plot(history["train_loss"], label="Train Loss")
    if "phase1_loss" in history:
        epochs_p1 = range(len(history["phase1_loss"]))
        ax1.plot(epochs_p1, history["phase1_loss"], label="Phase 1 (Local)")
    if "phase2_loss" in history:
        epochs_p2 = range(len(history["phase1_loss"]), len(history["phase1_loss"]) + len(history["phase2_loss"]))
        ax1.plot(epochs_p2, history["phase2_loss"], label="Phase 2 (Combine)")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.set_title(f"{model_name} - Training Loss")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Accuracy plot
    ax2 = axes[1]
    if "test_acc" in history:
        ax2.plot(history["test_acc"], label="Test Accuracy")
    if "test_acc_phase1" in history:
        epochs_p1 = range(len(history["test_acc_phase1"]))
        ax2.plot(epochs_p1, history["test_acc_phase1"], label="Phase 1 (Local)")
    if "test_acc_phase2" in history:
        epochs_p2 = range(len(history["test_acc_phase1"]), len(history["test_acc_phase1"]) + len(history["test_acc_phase2"]))
        ax2.plot(epochs_p2, history["test_acc_phase2"], label="Phase 2 (Combine)")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy (%)")
    ax2.set_title(f"{model_name} - Test Accuracy")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved plot to {save_path}")
    else:
        plt.show()

    plt.close()


def compare_results(results: Dict[str, Dict[str, Any]], save_path: Optional[str] = None):
    """Compare results from multiple models."""
    print("\n" + "=" * 70)
    print("COMPARISON RESULTS")
    print("=" * 70)

    # Find best test accuracy for each model
    best_accs = {}
    final_accs = {}

    for model_name, history in results.items():
        if "test_acc" in history:
            best_accs[model_name] = max(history["test_acc"])
            final_accs[model_name] = history["test_acc"][-1]
        elif "test_acc_phase2" in history:
            best_accs[model_name] = max(history["test_acc_phase2"])
            final_accs[model_name] = history["test_acc_phase2"][-1]
        elif "test_acc_phase1" in history:
            best_accs[model_name] = max(history["test_acc_phase1"])
            final_accs[model_name] = history["test_acc_phase1"][-1]

    # Print comparison table
    print(f"\n{'Model':<20} {'Best Acc':>12} {'Final Acc':>12}")
    print("-" * 46)
    for model_name in best_accs:
        print(f"{model_name:<20} {best_accs[model_name]:>11.2f}% {final_accs[model_name]:>11.2f}%")

    # Plot comparison
    fig, ax = plt.subplots(figsize=(10, 5))

    colors = {"baseline": "blue", "parallel": "green", "grid": "orange"}

    for model_name, history in results.items():
        if "test_acc" in history:
            ax.plot(history["test_acc"], label=model_name, color=colors.get(model_name, "gray"))
        elif "test_acc_phase1" in history and "test_acc_phase2" in history:
            combined = history["test_acc_phase1"] + history["test_acc_phase2"]
            ax.plot(combined, label=model_name, color=colors.get(model_name, "gray"))
            # Mark phase transition
            phase1_len = len(history["test_acc_phase1"])
            ax.axvline(x=phase1_len-0.5, color=colors.get(model_name, "gray"),
                      linestyle="--", alpha=0.3)

    ax.set_xlabel("Epoch")
    ax.set_ylabel("Test Accuracy (%)")
    ax.set_title("Model Comparison - Test Accuracy")
    ax.legend()
    ax.grid(True, alpha=0.3)

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved comparison plot to {save_path}")
    else:
        plt.show()

    plt.close()

    return best_accs, final_accs


@torch.no_grad()
def visualize_block_features(
    model,
    test_loader: DataLoader,
    device: str = "cpu",
    model_type: str = "parallel",
    num_samples: int = 1000,
    save_path: Optional[str] = None,
):
    """
    Visualize features from individual blocks using t-SNE.

    This helps answer: Do different blocks learn different features?
    """
    model.eval()

    all_features = {i: [] for i in range(3)}  # Up to 3 blocks
    all_labels = []

    sample_count = 0
    for data, target in test_loader:
        if sample_count >= num_samples:
            break

        data = data.to(device)

        if model_type == "parallel":
            # Get features from each parallel block
            for i, block in enumerate(model.blocks):
                feat = block(data)
                all_features[i].append(feat.cpu().numpy())

        elif model_type == "grid":
            # Get features from Row 1 blocks
            for i, block in enumerate(model.row1_blocks):
                feat = block(data)
                all_features[i].append(feat.cpu().numpy())

        all_labels.append(target.numpy())
        sample_count += data.size(0)

    # Concatenate features
    for i in all_features:
        if all_features[i]:
            all_features[i] = np.concatenate(all_features[i], axis=0)
    all_labels = np.concatenate(all_labels, axis=0)

    # Run t-SNE for each block's features
    fig, axes = plt.subplots(1, len([f for f in all_features.values() if len(f) > 0]),
                             figsize=(5 * len(all_features), 5))

    if len(all_features) == 1:
        axes = [axes]

    plot_idx = 0
    for block_idx, features in all_features.items():
        if len(features) == 0:
            continue

        print(f"Running t-SNE for Block {block_idx + 1}...")
        tsne = TSNE(n_components=2, random_state=42, perplexity=30)
        features_2d = tsne.fit_transform(features[:num_samples])

        ax = axes[plot_idx] if len(axes) > 1 else axes
        scatter = ax.scatter(features_2d[:, 0], features_2d[:, 1],
                            c=all_labels[:num_samples], cmap="tab10",
                            alpha=0.6, s=5)
        ax.set_title(f"Block {block_idx + 1} Features (t-SNE)")
        ax.set_xlabel("t-SNE 1")
        ax.set_ylabel("t-SNE 2")
        plt.colorbar(scatter, ax=ax, label="Digit Class")

        plot_idx += 1

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved feature visualization to {save_path}")
    else:
        plt.show()

    plt.close()


def print_summary(results: Dict[str, Dict[str, Any]]):
    """Print a summary of all training results."""
    print("\n" + "=" * 70)
    print("TRAINING SUMMARY")
    print("=" * 70)

    for model_name, history in results.items():
        print(f"\n{model_name.upper()}")

        if "train_loss" in history:
            print(f"  Training: Standard end-to-end")
            print(f"  Epochs: {len(history['train_loss'])}")
            print(f"  Final train loss: {history['train_loss'][-1]:.4f}")
            print(f"  Final test accuracy: {history['test_acc'][-1]:.2f}%")
            print(f"  Best test accuracy: {max(history['test_acc']):.2f}%")
            if history.get("epoch_times"):
                print(f"  Total training time: {sum(history['epoch_times']):.2f}s")

        else:
            print(f"  Training: Two-phase (local blocks, then combine)")
            if "phase1_loss" in history:
                print(f"  Phase 1 epochs: {len(history['phase1_loss'])}")
                print(f"  Phase 1 final loss: {history['phase1_loss'][-1]:.4f}")
            if "phase2_loss" in history:
                print(f"  Phase 2 epochs: {len(history['phase2_loss'])}")
                print(f"  Phase 2 final loss: {history['phase2_loss'][-1]:.4f}")

            final_acc = None
            if "test_acc_phase2" in history and history["test_acc_phase2"]:
                final_acc = history["test_acc_phase2"][-1]
            elif "test_acc_phase1" in history and history["test_acc_phase1"]:
                final_acc = history["test_acc_phase1"][-1]
            if final_acc:
                print(f"  Final test accuracy: {final_acc:.2f}%")
