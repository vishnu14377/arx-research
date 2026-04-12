# Locality-Sensitive Hashing for Similarity Search

## Concept

Locality-sensitive hashing (LSH) maps similar items to the same hash bucket
with high probability. Unlike cryptographic hashes, LSH preserves similarity.

## Applications

1. Approximate nearest neighbor search in high-dimensional spaces.
2. Duplicate detection in large document collections.
3. Clustering by hashing similar vectors together.

## Properties

- **Sub-linear query time**: O(n^ρ) where ρ < 1, compared to O(n) for brute force.
- **Probabilistic guarantees**: similar items collide with probability proportional to similarity.
- **Multiple hash tables**: increase recall by using several independent hash functions.

## Connection to Attention

LSH has been proposed for efficient attention (Reformer) by hashing query and key
vectors to identify which pairs are likely to have high attention weights, reducing
the search space from O(n²) to approximately O(n log n).
