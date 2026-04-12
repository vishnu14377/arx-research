# Self-Attention Mechanisms

## Overview

Self-attention computes a weighted sum of all positions in a sequence,
allowing each position to attend to every other position. The computational
cost is O(n²) in sequence length.

## Key Properties

1. Global receptive field — every token can attend to every other token.
2. Parallelizable — unlike recurrent architectures.
3. Quadratic complexity — the main bottleneck for long sequences.

## Variants

- **Multi-head attention**: multiple parallel attention heads capture different patterns.
- **Masked attention**: prevents attending to future positions (causal).
- **Cross-attention**: attends between two different sequences.
