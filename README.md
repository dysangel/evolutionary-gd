# Independent Block-wise Training Experiments

Testing the hypothesis that training efficiency in neural networks is bottlenecked by the inability to train small sub-networks locally.

## Quick Start

```bash
# Run all models on MNIST (5 seeds)
python experiments.py --seeds 5 --epochs 10

# Run specific models
python experiments.py --models baseline,parallel --seeds 5

# Run transformer experiments
python experiments.py --models transformer_e2e,transformer_local --seeds 5

# Full configuration sweep
python experiments.py --config-sweep --seeds 3
```

## Architecture Overview

### Baseline
Standard sequential MLP: 784 → 256 → 128 → 10

### Parallel Branches
3+ independent branches, each with local classification head, combined at the end.

### Grid Network
2×3 lattice with mixing between rows.

### Transformer Variants
- **End-to-end**: Standard ViT-style transformer
- **Local**: Each layer has local head, trains independently

## Training Protocol

Two-phase training for local models:
1. **Phase 1**: Train blocks locally (each with own loss)
2. **Phase 2**: Train combination layer (blocks frozen)

## Results

See [results/mnist/RESULTS.md](results/mnist/RESULTS.md) for detailed results.

### Summary (MNIST, 5 seeds)

| Model | Accuracy | Std |
|-------|----------|-----|
| Baseline | 97.84% | ±0.18% |
| **Parallel** | **98.19%** | **±0.06%** |

## Documentation

- [Hypothesis](docs/HYPOTHESIS.md) - Core idea and expected outcomes
- [Results](results/mnist/RESULTS.md) - Detailed MNIST results

## Project Structure

```
mini-gan/
├── config.py           # Hyperparameters
├── data.py             # MNIST loader
├── main.py             # Single experiment runner
├── experiments.py      # Multi-seed experiment runner
├── train.py            # Training loops for all models
├── evaluate.py         # Evaluation and plotting
├── models/
│   ├── block.py        # TrainableBlock
│   ├── baseline.py     # Sequential MLP
│   ├── parallel.py     # Parallel branches
│   ├── grid.py         # 2×3 grid with mixing
│   └── transformer.py  # Transformer variants
├── docs/
│   └── HYPOTHESIS.md   # Hypothesis documentation
├── results/
│   └── mnist/          # MNIST experiment results
└── outputs/            # Generated plots and weights
```

## Key Findings

1. **Local training doesn't hurt** - Parallel branches match or beat baseline
2. **Lower variance** - 3× more stable across seeds
3. **Faster convergence** - Blocks learn independently, converge faster
4. **Fewer parameters** - Better accuracy with fewer params

## Next Steps

- [ ] Test on Fashion-MNIST
- [ ] Test on CIFAR-10
- [ ] Ablation: End-to-end parallel training
- [ ] Vary number of branches (2, 5, 7, 10)
- [ ] Biologically-inspired local learning rules
