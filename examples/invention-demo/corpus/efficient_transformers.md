# Efficient Transformers

## The Long-Sequence Problem

Standard transformers have O(n²) time and memory complexity in sequence length.
For sequences of 10,000+ tokens, this becomes prohibitive.

## Approaches

1. **Sparse attention**: only attend to a subset of positions (e.g., local windows + global tokens).
2. **Linear attention**: approximate softmax attention with kernel methods to achieve O(n) complexity.
3. **Flash attention**: optimize memory access patterns without changing the attention mechanism.
4. **Chunked attention**: process the sequence in fixed-size chunks with cross-chunk communication.

## Open Problems

- Sparse patterns must be chosen carefully — random sparsity loses important connections.
- Linear attention approximations can degrade quality on tasks requiring precise attention.
- No approach fully matches dense attention quality at O(n) cost.
