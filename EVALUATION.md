# Honest Evaluation: Evolutionary Gradient Descent

## What We Tested

A training approach that adds random exploration around gradient descent:
1. **Branching**: Create multiple model copies with random noise
2. **Lookahead**: Train each branch for several steps
3. **Selection**: Keep the best performing branch

## Statistical Results

### 60-second runs (8 seeds)
| Approach | Mean Loss | Std Dev | Win Rate |
|----------|-----------|---------|----------|
| Standard GD | **3.1138** | ±0.0003 | 8/8 (100%) |
| Dynamic MCGD | 3.1197 | ±0.0004 | 0/8 (0%) |

**Standard GD wins decisively.**

### 120-second runs (6 seeds)
| Approach | Mean Loss | Std Dev | Win Rate |
|----------|-----------|---------|----------|
| Standard GD | **3.1137** | ±0.0009 | 6/6 (100%) |
| Dynamic MCGD | 3.1175 | ±0.0017 | 0/6 (0%) |

**Standard GD still wins, though gap narrowed slightly.**

## What Went Wrong

The approach did NOT live up to initial promising single-run results because:

1. **Overhead costs**: Branching + lookahead consumes training time that could be spent on more gradient steps
2. **Task difficulty**: This character-level LM task may not benefit from exploration - gradient descent is already efficient
3. **Hyperparameters**: Our branching conditions might be triggering at wrong times
4. **Network size**: At ~445K params, the network is small enough that standard training works well

## What We Learned

1. **Initial results can be misleading** - single runs showed promise, but statistical testing revealed the truth
2. **Exploration has costs** - random perturbations + extra training steps aren't free
3. **More branches ≠ better** - seed 1 with 21 branches was closest to winning
4. **Standard GD is surprisingly robust** - hard to beat on this task

## Still Worth Exploring

1. **More samples, less depth** - 16 branches with 1-step lookahead?
2. **Better branching triggers** - gradient norm, not just loss plateau?
3. **Different tasks** - harder optimization landscapes where exploration helps more?
4. **Larger networks** - where local minima are more of a problem?
5. **Beam search with pruning** - focus computation on promising branches

## Conclusion

**Current verdict**: Evolutionary GD does NOT beat standard gradient descent on this task with these hyperparameters. The concept is interesting, but needs more work to find where/when it's beneficial.

Science means reporting negative results too. The initial excitement from single runs didn't hold up to statistical testing.
