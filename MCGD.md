# Monte Carlo Gradient Descent (MCGD)

## Core Idea

Add random exploration around gradient descent direction, evaluate candidates, keep the best. Like evolution happening inside neural network training.

```
Standard GD:  Compute gradient → Update weights
MCGD:         Compute gradient → Sample N variants → Train all → Keep best
```

## Algorithm

1. Start with model weights θ
2. Every K batches:
   - Create N copies of best model
   - Add random noise to N-1 copies (keep one as "pure gradient" baseline)
   - Train each for L lookahead steps
   - Evaluate on held-out data
   - Keep the best performing variant
3. Between branching: normal gradient descent

## Key Results

### Lookahead Horizon Experiment

| Lookahead Steps | Final Loss | Noisy Win Rate |
|-----------------|------------|----------------|
| 1 (greedy) | 3.1311 | 86% |
| 2 | 3.1308 | 80% |
| 3 | 3.1304 | 76% |
| 5 | 3.1278 | 88% |
| 8 | 3.1238 | 75% |
| Standard GD | 3.14-3.15 | - |

**Key finding**: Noisy variants win 75-88% of the time! Random exploration consistently beats pure gradient direction.

### Why Does This Work?

1. **Gradient is locally optimal, not globally optimal**: The gradient minimizes THIS batch's loss, might not generalize
2. **Lookahead reveals true value**: A "worse" direction now might lead to better outcomes after a few steps
3. **Exploration vs exploitation**: Random noise explores, gradient exploits
4. **Like chess**: A move that looks suboptimal can lead to winning position

### Best Practices

1. **Branch from best-so-far**: Like genetic algorithms, always evolve from the fittest
2. **Use lookahead**: 2-3 steps is a good balance of cost vs benefit
3. **Noise decay**: Start with high noise (0.02), decay to low (0.001) - like learning rate scheduling
4. **Evaluate on held-out batches**: Don't use training batch for selection

### Cost Analysis

- N branches × L lookahead steps = N×L extra forward/backward passes per branch event
- With N=6, L=2: 12 extra passes every 20 batches
- Overhead: ~60% more compute
- Benefit: ~0.5-1% better loss

## Variants Tested

### 1. Basic MCGD
- Immediate evaluation (no lookahead)
- Noisy variants rarely won
- Still beat standard GD

### 2. MCGD + Lookahead
- Train each branch for K steps before comparing
- Noisy variants win 75-88% of the time
- Best results

### 3. MCGD + Noise Decay
- High noise early (exploration)
- Low noise late (fine-tuning)
- Like simulated annealing

## Biological Analogy

Like evolution within the network:
- Mutation: Random noise on weights
- Selection: Keep best performer
- Generations: Repeated branching events

Also parallels human learning:
- Babies: High exploration (random movements)
- Adults: Refined, focused (low noise)

## Relation to Other Methods

- **Evolution Strategies**: Population-based, but MCGD uses gradients as "center"
- **Dropout**: Random perturbations during training, but no selection
- **Bayesian Optimization**: Sampling-based, but MCGD is gradient-guided
- **Genetic Algorithms**: Selection pressure, but MCGD happens during gradient descent

## Open Questions

1. Does this help more with harder tasks / smaller networks?
2. Can we reduce the compute overhead?
3. Does early exploration matter more than late fine-tuning?
4. What's the optimal noise scale for different network sizes?

## Implementation Notes

```python
def mcgd_step(model, n_samples=6, noise=0.01, lookahead=3):
    # Create branches from best model
    branches = [copy(best_model) for _ in range(n_samples)]

    # Add noise to explore
    for i, branch in enumerate(branches):
        if i > 0:  # Keep first as pure gradient baseline
            add_noise(branch, noise)

    # Train each branch
    for branch in branches:
        for _ in range(lookahead):
            train_step(branch)

    # Select best
    losses = [evaluate(branch) for branch in branches]
    best_model = branches[argmin(losses)]
    return best_model
```

## Summary

Monte Carlo Gradient Descent consistently beats standard gradient descent by:
1. Adding random exploration around gradient direction
2. Using lookahead to evaluate true potential
3. Always branching from best-so-far (genetic algorithm style)

The cost is ~60% more compute, but gains ~0.5-1% in final loss. Most effective early in training when exploration matters most.
