"""
Main entry point for Independent Block-wise Training experiments.

Usage:
    python main.py --model baseline --epochs 20
    python main.py --model parallel --epochs 10 --epochs-combine 10
    python main.py --model grid --epochs 10 --epochs-combine 10
    python main.py --model all  # Run all models for comparison
"""
import argparse
import torch
import time

from config import Config, BaselineConfig, ParallelConfig, GridConfig, get_config
from data import get_mnist_loaders
from models import BaselineMLP, ParallelBranches, GridNetwork
from train import train_baseline, train_parallel, train_grid
from evaluate import plot_training_history, compare_results, print_summary


def main():
    parser = argparse.ArgumentParser(description="Independent Block-wise Training Experiments")

    parser.add_argument(
        "--model",
        type=str,
        default="all",
        choices=["baseline", "parallel", "grid", "all"],
        help="Which model to train",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=20,
        help="Number of epochs (or epochs for Phase 1 in experimental models)",
    )
    parser.add_argument(
        "--epochs-combine",
        type=int,
        default=10,
        help="Number of epochs for combine layer training (experimental models only)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
        help="Batch size",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=0.001,
        help="Learning rate",
    )
    parser.add_argument(
        "--hidden-dim",
        type=int,
        default=128,
        help="Hidden dimension per block",
    )
    parser.add_argument(
        "--no-cuda",
        action="store_true",
        help="Disable CUDA training",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="./outputs",
        help="Output directory for plots and results",
    )

    args = parser.parse_args()

    # Device setup
    use_cuda = torch.cuda.is_available() and not args.no_cuda

    # Check for MPS (Apple Silicon)
    if torch.backends.mps.is_available() and not args.no_cuda:
        device = torch.device("mps")
        print(f"Using MPS (Apple Silicon GPU)")
    elif use_cuda:
        device = torch.device("cuda")
        print(f"Using CUDA GPU: {torch.cuda.get_device_name(0)}")
    else:
        device = torch.device("cpu")
        print(f"Using CPU")

    # Load data
    print("\nLoading MNIST dataset...")
    train_loader, test_loader = get_mnist_loaders(
        batch_size=args.batch_size,
        flatten=True,
    )
    print(f"Training samples: {len(train_loader.dataset)}")
    print(f"Test samples: {len(test_loader.dataset)}")

    # Results storage
    results = {}

    # Train baseline
    if args.model in ["baseline", "all"]:
        print("\n" + "=" * 70)
        print("TRAINING BASELINE MODEL")
        print("=" * 70)

        model = BaselineMLP(
            input_dim=784,
            hidden_dim=args.hidden_dim,
            num_classes=10,
            num_layers=3,
        )
        print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")

        start_time = time.time()
        history = train_baseline(
            model=model,
            train_loader=train_loader,
            test_loader=test_loader,
            num_epochs=args.epochs,
            lr=args.lr,
            device=device,
        )
        total_time = time.time() - start_time
        print(f"\nTotal training time: {total_time:.2f}s")

        results["baseline"] = history
        plot_training_history(history, "Baseline", f"{args.output_dir}/baseline_history.png")

    # Train parallel branches
    if args.model in ["parallel", "all"]:
        print("\n" + "=" * 70)
        print("TRAINING PARALLEL BRANCHES MODEL")
        print("=" * 70)

        model = ParallelBranches(
            input_dim=784,
            hidden_dim=args.hidden_dim,
            block_output_dim=64,
            num_classes=10,
            num_branches=3,
        )
        print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")

        start_time = time.time()
        history = train_parallel(
            model=model,
            train_loader=train_loader,
            test_loader=test_loader,
            num_epochs_blocks=args.epochs,
            num_epochs_combine=args.epochs_combine,
            lr=args.lr,
            device=device,
        )
        total_time = time.time() - start_time
        print(f"\nTotal training time: {total_time:.2f}s")

        results["parallel"] = history
        plot_training_history(history, "Parallel Branches", f"{args.output_dir}/parallel_history.png")

    # Train grid network
    if args.model in ["grid", "all"]:
        print("\n" + "=" * 70)
        print("TRAINING GRID NETWORK MODEL")
        print("=" * 70)

        model = GridNetwork(
            input_dim=784,
            hidden_dim=args.hidden_dim,
            block_output_dim=64,
            num_classes=10,
            num_blocks_per_row=3,
            mixing_type="concat",
        )
        print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")

        start_time = time.time()
        history = train_grid(
            model=model,
            train_loader=train_loader,
            test_loader=test_loader,
            num_epochs_blocks=args.epochs,
            num_epochs_combine=args.epochs_combine,
            lr=args.lr,
            device=device,
        )
        total_time = time.time() - start_time
        print(f"\nTotal training time: {total_time:.2f}s")

        results["grid"] = history
        plot_training_history(history, "Grid Network", f"{args.output_dir}/grid_history.png")

    # Print summary and comparison
    print_summary(results)

    if len(results) > 1:
        compare_results(results, f"{args.output_dir}/comparison.png")

    print("\n" + "=" * 70)
    print("EXPERIMENT COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()
