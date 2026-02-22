"""
Multi-seed experiment runner with configuration sweeps.

Usage:
    python experiments.py --seeds 5 --epochs 10
    python experiments.py --config-sweep --seeds 3
"""
import argparse
import torch
import json
import numpy as np
from pathlib import Path
from datetime import datetime
from tqdm import tqdm
from typing import Dict, List, Any
from dataclasses import dataclass, asdict

from data import get_mnist_loaders
from data_fashion import get_fashion_mnist_loaders
from models import BaselineMLP, ParallelBranches, GridNetwork, TransformerEncoder, LocalTransformer, ParallelTransformer
from train import (
    train_baseline, train_parallel, train_grid,
    train_transformer_baseline, train_transformer_local, train_parallel_transformer
)


@dataclass
class ExperimentConfig:
    """Configuration for a single experiment."""
    name: str
    model_type: str
    hidden_dim: int
    num_branches: int = 3  # for parallel
    num_blocks_per_row: int = 3  # for grid
    block_output_dim: int = 64
    num_layers: int = 3  # for transformer
    epochs_phase1: int = 10
    epochs_phase2: int = 10


# Configuration presets to test
CONFIG_SWEEP = [
    # Baseline configurations
    ExperimentConfig("baseline_128", "baseline", hidden_dim=128, epochs_phase1=20),
    ExperimentConfig("baseline_256", "baseline", hidden_dim=256, epochs_phase1=20),

    # Parallel: vary number of branches
    ExperimentConfig("parallel_2branch", "parallel", hidden_dim=128, num_branches=2),
    ExperimentConfig("parallel_3branch", "parallel", hidden_dim=128, num_branches=3),
    ExperimentConfig("parallel_5branch", "parallel", hidden_dim=128, num_branches=5),
    ExperimentConfig("parallel_7branch", "parallel", hidden_dim=64, num_branches=7),

    # Parallel: vary block width
    ExperimentConfig("parallel_wide", "parallel", hidden_dim=256, num_branches=3),
    ExperimentConfig("parallel_narrow", "parallel", hidden_dim=64, num_branches=3),

    # Grid: vary structure
    ExperimentConfig("grid_2x2", "grid", hidden_dim=128, num_blocks_per_row=2),
    ExperimentConfig("grid_2x3", "grid", hidden_dim=128, num_blocks_per_row=3),
    ExperimentConfig("grid_2x4", "grid", hidden_dim=96, num_blocks_per_row=4),

    # Transformer: end-to-end vs local vs parallel
    ExperimentConfig("transformer_e2e", "transformer_e2e", hidden_dim=128, num_layers=3, epochs_phase1=20),
    ExperimentConfig("transformer_local", "transformer_local", hidden_dim=128, num_layers=3),
    ExperimentConfig("transformer_parallel", "transformer_parallel", hidden_dim=128, num_layers=2, num_branches=3),
]


def set_seed(seed: int):
    """Set all random seeds for reproducibility."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_single_experiment(
    config: ExperimentConfig,
    train_loader,
    test_loader,
    device: str,
    seed: int,
    lr: float = 0.001,
) -> Dict[str, Any]:
    """Run a single experiment with given config and seed."""

    set_seed(seed)

    if config.model_type == "baseline":
        model = BaselineMLP(
            input_dim=784,
            hidden_dim=config.hidden_dim,
            num_classes=10,
            num_layers=3,
        )
        history = train_baseline(
            model=model,
            train_loader=train_loader,
            test_loader=test_loader,
            num_epochs=config.epochs_phase1,
            lr=lr,
            device=device,
        )
        best_test_acc = max(history["test_acc"])
        final_test_acc = history["test_acc"][-1]
        convergence_epoch = int(np.argmax(np.array(history["test_acc"]) > 95.0) + 1) if max(history["test_acc"]) > 95 else config.epochs_phase1

    elif config.model_type == "parallel":
        model = ParallelBranches(
            input_dim=784,
            hidden_dim=config.hidden_dim,
            block_output_dim=config.block_output_dim,
            num_classes=10,
            num_branches=config.num_branches,
        )
        history = train_parallel(
            model=model,
            train_loader=train_loader,
            test_loader=test_loader,
            num_epochs_blocks=config.epochs_phase1,
            num_epochs_combine=config.epochs_phase2,
            lr=lr,
            device=device,
        )
        best_test_acc = max(history["test_acc_phase2"])
        final_test_acc = history["test_acc_phase2"][-1]
        # Convergence in phase 1 (local training)
        phase1_accs = history["test_acc_phase1"]
        convergence_epoch = int(np.argmax(np.array(phase1_accs) > 90.0) + 1) if max(phase1_accs) > 90 else config.epochs_phase1

    elif config.model_type == "grid":
        model = GridNetwork(
            input_dim=784,
            hidden_dim=config.hidden_dim,
            block_output_dim=config.block_output_dim,
            num_classes=10,
            num_blocks_per_row=config.num_blocks_per_row,
            mixing_type="concat",
        )
        history = train_grid(
            model=model,
            train_loader=train_loader,
            test_loader=test_loader,
            num_epochs_blocks=config.epochs_phase1,
            num_epochs_combine=config.epochs_phase2,
            lr=lr,
            device=device,
        )
        best_test_acc = max(history["test_acc_phase2"])
        final_test_acc = history["test_acc_phase2"][-1]
        phase1_accs = history["test_acc_phase1"]
        convergence_epoch = int(np.argmax(np.array(phase1_accs) > 90.0) + 1) if max(phase1_accs) > 90 else config.epochs_phase1

    elif config.model_type == "transformer_e2e":
        model = TransformerEncoder(
            input_dim=784,
            num_classes=10,
            num_layers=config.num_layers,
            embed_dim=config.hidden_dim,
            num_heads=4,
            ff_dim=config.hidden_dim * 2,
            dropout=0.1,
            num_patches=16,
        )
        history = train_transformer_baseline(
            model=model,
            train_loader=train_loader,
            test_loader=test_loader,
            num_epochs=config.epochs_phase1,
            lr=lr,
            device=device,
        )
        best_test_acc = max(history["test_acc"])
        final_test_acc = history["test_acc"][-1]
        convergence_epoch = int(np.argmax(np.array(history["test_acc"]) > 95.0) + 1) if max(history["test_acc"]) > 95 else config.epochs_phase1

    elif config.model_type == "transformer_local":
        model = LocalTransformer(
            input_dim=784,
            num_classes=10,
            num_layers=config.num_layers,
            embed_dim=config.hidden_dim,
            num_heads=4,
            ff_dim=config.hidden_dim * 2,
            dropout=0.1,
            num_patches=16,
        )
        history = train_transformer_local(
            model=model,
            train_loader=train_loader,
            test_loader=test_loader,
            num_epochs_blocks=config.epochs_phase1,
            num_epochs_combine=config.epochs_phase2,
            lr=lr,
            device=device,
        )
        best_test_acc = max(history["test_acc_phase2"])
        final_test_acc = history["test_acc_phase2"][-1]
        phase1_accs = history["test_acc_phase1"]
        convergence_epoch = int(np.argmax(np.array(phase1_accs) > 90.0) + 1) if max(phase1_accs) > 90 else config.epochs_phase1

    elif config.model_type == "transformer_parallel":
        model = ParallelTransformer(
            input_dim=784,
            num_classes=10,
            num_branches=config.num_branches,
            num_layers_per_branch=config.num_layers,
            embed_dim=config.hidden_dim,
            num_heads=4,
            ff_dim=config.hidden_dim * 2,
            dropout=0.1,
            num_patches=16,
        )
        history = train_parallel_transformer(
            model=model,
            train_loader=train_loader,
            test_loader=test_loader,
            num_epochs_branches=config.epochs_phase1,
            num_epochs_combine=config.epochs_phase2,
            lr=lr,
            device=device,
        )
        best_test_acc = max(history["test_acc_phase2"])
        final_test_acc = history["test_acc_phase2"][-1]
        phase1_accs = history["test_acc_phase1"]
        convergence_epoch = int(np.argmax(np.array(phase1_accs) > 90.0) + 1) if max(phase1_accs) > 90 else config.epochs_phase1

    else:
        raise ValueError(f"Unknown model type: {config.model_type}")

    num_params = sum(p.numel() for p in model.parameters())

    return {
        "seed": seed,
        "best_test_acc": best_test_acc,
        "final_test_acc": final_test_acc,
        "convergence_epoch": convergence_epoch,
        "num_params": num_params,
        "config": asdict(config),
    }


def run_multi_seed_experiment(
    config: ExperimentConfig,
    train_loader,
    test_loader,
    device: str,
    num_seeds: int,
    base_seed: int = 42,
    lr: float = 0.001,
) -> Dict[str, Any]:
    """Run experiment multiple times with different seeds."""

    results = []

    for seed_offset in tqdm(range(num_seeds), desc=f"{config.name}"):
        seed = base_seed + seed_offset * 1000
        result = run_single_experiment(
            config=config,
            train_loader=train_loader,
            test_loader=test_loader,
            device=device,
            seed=seed,
            lr=lr,
        )
        results.append(result)

    # Aggregate statistics
    best_accs = [r["best_test_acc"] for r in results]
    final_accs = [r["final_test_acc"] for r in results]
    conv_epochs = [r["convergence_epoch"] for r in results]

    return {
        "config_name": config.name,
        "model_type": config.model_type,
        "num_seeds": num_seeds,
        "results": results,
        "statistics": {
            "best_test_acc": {
                "mean": np.mean(best_accs),
                "std": np.std(best_accs),
                "min": np.min(best_accs),
                "max": np.max(best_accs),
            },
            "final_test_acc": {
                "mean": np.mean(final_accs),
                "std": np.std(final_accs),
                "min": np.min(final_accs),
                "max": np.max(final_accs),
            },
            "convergence_epoch": {
                "mean": np.mean(conv_epochs),
                "std": np.std(conv_epochs),
                "min": np.min(conv_epochs),
                "max": np.max(conv_epochs),
            },
            "num_params": results[0]["num_params"],
        },
    }


def print_results_table(all_results: List[Dict]):
    """Print a nice table of results."""

    print("\n" + "=" * 90)
    print("EXPERIMENT RESULTS SUMMARY")
    print("=" * 90)
    print(f"{'Config':<20} {'Type':<10} {'Best Acc':<20} {'Final Acc':<20} {'Conv Ep':<12} {'Params':<10}")
    print("-" * 90)

    for result in all_results:
        stats = result["statistics"]
        best = stats["best_test_acc"]
        final = stats["final_test_acc"]
        conv = stats["convergence_epoch"]

        print(f"{result['config_name']:<20} "
              f"{result['model_type']:<10} "
              f"{best['mean']:.2f} ± {best['std']:.2f}%    "
              f"{final['mean']:.2f} ± {final['std']:.2f}%    "
              f"{conv['mean']:.1f} ± {conv['std']:.1f}    "
              f"{stats['num_params']:,}")

    print("=" * 90)


def plot_comparison(all_results: List[Dict], output_path: str):
    """Create comparison plots with error bars."""

    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # Group by model type
    by_type = {}
    for result in all_results:
        mtype = result["model_type"]
        if mtype not in by_type:
            by_type[mtype] = []
        by_type[mtype].append(result)

    colors = {"baseline": "blue", "parallel": "green", "grid": "orange", "transformer_e2e": "red", "transformer_local": "purple", "transformer_parallel": "cyan"}

    # Plot 1: Best accuracy comparison
    ax1 = axes[0]
    for mtype, results in by_type.items():
        names = [r["config_name"] for r in results]
        means = [r["statistics"]["best_test_acc"]["mean"] for r in results]
        stds = [r["statistics"]["best_test_acc"]["std"] for r in results]
        x = range(len(names))
        ax1.errorbar(x, means, yerr=stds, fmt='o-', label=mtype, color=colors.get(mtype, 'gray'), capsize=5)
    ax1.set_xlabel("Configuration")
    ax1.set_ylabel("Best Test Accuracy (%)")
    ax1.set_title("Best Accuracy by Configuration")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Plot 2: Convergence speed
    ax2 = axes[1]
    for mtype, results in by_type.items():
        names = [r["config_name"] for r in results]
        means = [r["statistics"]["convergence_epoch"]["mean"] for r in results]
        stds = [r["statistics"]["convergence_epoch"]["std"] for r in results]
        x = range(len(names))
        ax2.errorbar(x, means, yerr=stds, fmt='o-', label=mtype, color=colors.get(mtype, 'gray'), capsize=5)
    ax2.set_xlabel("Configuration")
    ax2.set_ylabel("Epochs to 90% (or 95% for baseline)")
    ax2.set_title("Convergence Speed")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    # Plot 3: Accuracy vs Parameters
    ax3 = axes[2]
    for mtype, results in by_type.items():
        params = [r["statistics"]["num_params"] / 1000 for r in results]  # in K
        means = [r["statistics"]["best_test_acc"]["mean"] for r in results]
        stds = [r["statistics"]["best_test_acc"]["std"] for r in results]
        ax3.errorbar(params, means, yerr=stds, fmt='o', label=mtype, color=colors.get(mtype, 'gray'), capsize=5)
    ax3.set_xlabel("Parameters (K)")
    ax3.set_ylabel("Best Test Accuracy (%)")
    ax3.set_title("Accuracy vs Model Size")
    ax3.legend()
    ax3.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    print(f"Saved comparison plot to {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Multi-seed experiments for block-wise training")
    parser.add_argument("--seeds", type=int, default=5, help="Number of seeds per configuration")
    parser.add_argument("--base-seed", type=int, default=42, help="Base random seed")
    parser.add_argument("--epochs", type=int, default=10, help="Epochs per phase")
    parser.add_argument("--batch-size", type=int, default=64, help="Batch size")
    parser.add_argument("--lr", type=float, default=0.001, help="Learning rate")
    parser.add_argument("--config-sweep", action="store_true", help="Run all configurations")
    parser.add_argument("--models", type=str, default="all", help="Models to run: baseline,parallel,grid,all")
    parser.add_argument("--dataset", type=str, default="mnist", choices=["mnist", "fashion"], help="Dataset to use")
    parser.add_argument("--output-dir", type=str, default="./outputs/experiments", help="Output directory")
    parser.add_argument("--quick", action="store_true", help="Quick test with 2 seeds")

    args = parser.parse_args()

    if args.quick:
        args.seeds = 2
        args.epochs = 5

    # Setup
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # Device
    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    print(f"Using device: {device}")

    # Data
    # Data
    if args.dataset == "fashion":
        print("\nLoading Fashion-MNIST...")
        train_loader, test_loader = get_fashion_mnist_loaders(batch_size=args.batch_size, flatten=True)
        # Update output dir for fashion
        output_dir = Path(args.output_dir.replace("experiments", "experiments_fashion"))
    else:
        print("\nLoading MNIST...")
        train_loader, test_loader = get_mnist_loaders(batch_size=args.batch_size, flatten=True)

    # Select configurations
    if args.config_sweep:
        configs = CONFIG_SWEEP
    else:
        # Default: compare all architectures with default settings
        configs = [
            ExperimentConfig("baseline", "baseline", hidden_dim=128, epochs_phase1=args.epochs * 2),
            ExperimentConfig("parallel_3branch", "parallel", hidden_dim=128, num_branches=3,
                           epochs_phase1=args.epochs, epochs_phase2=args.epochs),
            ExperimentConfig("grid_2x3", "grid", hidden_dim=128, num_blocks_per_row=3,
                           epochs_phase1=args.epochs, epochs_phase2=args.epochs),
            ExperimentConfig("transformer_e2e", "transformer_e2e", hidden_dim=128, num_layers=3,
                           epochs_phase1=args.epochs * 2),
            ExperimentConfig("transformer_local", "transformer_local", hidden_dim=128, num_layers=3,
                           epochs_phase1=args.epochs, epochs_phase2=args.epochs),
            ExperimentConfig("transformer_parallel", "transformer_parallel", hidden_dim=128, num_layers=2, num_branches=3,
                           epochs_phase1=args.epochs, epochs_phase2=args.epochs),
        ]

        # Filter by requested models
        if args.models != "all":
            requested = args.models.split(",")
            configs = [c for c in configs if c.model_type in requested]

    # Run experiments
    all_results = []

    print(f"\nRunning {len(configs)} configurations x {args.seeds} seeds = {len(configs) * args.seeds} total runs")
    print("=" * 70)

    for config in configs:
        print(f"\n>>> Running: {config.name}")
        result = run_multi_seed_experiment(
            config=config,
            train_loader=train_loader,
            test_loader=test_loader,
            device=device,
            num_seeds=args.seeds,
            base_seed=args.base_seed,
            lr=args.lr,
        )
        all_results.append(result)

        # Print intermediate result
        stats = result["statistics"]
        print(f"    Best: {stats['best_test_acc']['mean']:.2f} ± {stats['best_test_acc']['std']:.2f}%")

    # Save results
    results_file = output_dir / f"results_{timestamp}.json"
    with open(results_file, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved results to {results_file}")

    # Print summary table
    print_results_table(all_results)

    # Create plots
    plot_file = output_dir / f"comparison_{timestamp}.png"
    plot_comparison(all_results, str(plot_file))

    # Print key findings
    print("\n" + "=" * 70)
    print("KEY FINDINGS")
    print("=" * 70)

    baseline_results = [r for r in all_results if r["model_type"] == "baseline"]
    parallel_results = [r for r in all_results if r["model_type"] == "parallel"]
    grid_results = [r for r in all_results if r["model_type"] == "grid"]

    if baseline_results and parallel_results:
        best_baseline = baseline_results[0]["statistics"]["best_test_acc"]
        best_parallel = max(parallel_results, key=lambda r: r["statistics"]["best_test_acc"]["mean"])

        print(f"\nBaseline: {best_baseline['mean']:.2f} ± {best_baseline['std']:.2f}%")
        print(f"Best Parallel ({best_parallel['config_name']}): "
              f"{best_parallel['statistics']['best_test_acc']['mean']:.2f} ± "
              f"{best_parallel['statistics']['best_test_acc']['std']:.2f}%")

        # Check if difference is significant (rough check)
        diff = best_parallel["statistics"]["best_test_acc"]["mean"] - best_baseline["mean"]
        combined_std = np.sqrt(best_parallel["statistics"]["best_test_acc"]["std"]**2 +
                               best_baseline["std"]**2)

        if diff > 2 * combined_std:
            print(f"\n>>> Parallel significantly outperforms baseline (diff={diff:.2f}%, 2σ={2*combined_std:.2f}%)")
        elif diff > combined_std:
            print(f"\n>>> Parallel somewhat outperforms baseline (diff={diff:.2f}%, 1σ={combined_std:.2f}%)")
        else:
            print(f"\n>>> No significant difference (diff={diff:.2f}%, 1σ={combined_std:.2f}%)")

    if baseline_results and grid_results:
        best_grid = max(grid_results, key=lambda r: r["statistics"]["best_test_acc"]["mean"])
        print(f"\nBest Grid ({best_grid['config_name']}): "
              f"{best_grid['statistics']['best_test_acc']['mean']:.2f} ± "
              f"{best_grid['statistics']['best_test_acc']['std']:.2f}%")


if __name__ == "__main__":
    main()
