# Cortical Column Experiments

## Inspiration

The cortical column hypothesis (Mountcastle, Hawkins/Numenta):
- Cortex is made of ~100,000 repeating columns
- Each column has 6 layers doing similar computation
- Columns are redundant - many process the same input
- They vote/consensus to form perceptions (Thousand Brains Theory)

## Key Difference from MoE

- **MoE**: Experts specialize on different inputs
- **Cortical columns**: Redundancy - all columns see same input, learn similar things, vote on output

## Architecture Ideas

### Basic Column Structure
```
Input → [Column 1] → vote
     → [Column 2] → vote  → Consensus → Output
     → [Column N] → vote
```

Each column is a small network (e.g., 3-4 layers) that:
1. Sees the full input
2. Processes independently
3. Produces its own prediction
4. Votes with other columns

### Learning Approaches to Try

1. **End-to-end backprop** (baseline)
   - Train all columns together with standard backprop

2. **Local column learning**
   - Each column trains independently on the task
   - No gradient flow between columns
   - Voting layer combines predictions

3. **Interleaved local + global**
   - Mostly local column training
   - Occasional global coordination

4. **Evolutionary/MCGD on columns**
   - Spawn column variants
   - Select best performers
   - Column-level evolution

### Column Communication

Columns in cortex communicate horizontally. Ideas:
- **No communication** (simplest baseline)
- **Neighbor communication** (each column talks to neighbors)
- **Consensus rounds** (columns iteratively agree)
- **Attention between columns**

## Implementation Plan

1. Start with simple voting: N columns, average/weighted vote
2. Test local vs global training
3. Add column communication
4. Scale to more columns
5. Try evolutionary ideas at column level

## Why This Is Interesting

- More brain-like architecture
- Redundancy provides robustness
- Local learning is more parallelizable
- Voting might improve generalization
- Natural fit for distributed systems

## Datasets to Try

- MNIST (simple, fast iteration)
- Shakespeare (character-level LM)
- Eventually: harder tasks where redundancy helps
