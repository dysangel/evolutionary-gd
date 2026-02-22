# Hypothesis: Local Block-wise Training

## Core Idea

Training efficiency in neural networks may be bottlenecked by the inability to train small sub-networks locally (independent of the whole). End-to-end backpropagation creates tight coupling between layers, which may:

1. **Slow convergence** - Gradients must flow through many layers
2. **Create harmful dependencies** - Layers co-adapt in ways that hurt generalization
3. **Prevent parallelization** - All layers must be updated together

## Proposed Solution

Train small blocks independently, then combine them:

1. **Phase 1 (Local)**: Each block trains with its own loss function
2. **Phase 2 (Combine)**: Train only the combination layer (blocks frozen)

## Architectures to Test

### Baseline
Standard sequential MLP: 784 → 256 → 128 → 10

### Parallel Branches
3 parallel branches, each processing the full input:
- Branch 1: 784 → 64 → 64 → local_head
- Branch 2: 784 → 64 → 64 → local_head
- Branch 3: 784 → 64 → 64 → local_head
- Combine: concat(branches) → 10

### Grid Network
2×3 grid with mixing between rows:
- Row 1: 3 blocks processing input
- Mixing: Combine row 1 outputs
- Row 2: 3 blocks processing mixed features
- Combine: concat(row2) → 10

### Transformer Variants
- **End-to-end**: Standard ViT-style transformer
- **Local**: Each transformer layer has local head, trains independently

## Key Questions

1. Does local training hurt performance? (vs baseline)
2. Does local training help convergence speed?
3. Is the benefit from regularization or architecture?
4. Does the effect scale to harder datasets?
5. Does it work with attention-based architectures?

## Expected Outcomes

- **If hypothesis is correct**: Local training matches or beats baseline
- **If hypothesis is wrong**: Local training underperforms significantly

## Related Work

- **Mixture of Experts**: Routes inputs to experts, but trains end-to-end
- **Dropout**: Breaks co-adaptation via random masking
- **Greedy Layer-wise Training**: Hinton 2006, Bengio 2007
- **Brain-inspired learning**: No global backprop, only local signals
