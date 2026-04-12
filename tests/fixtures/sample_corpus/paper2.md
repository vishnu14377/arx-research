# Attention Is All You Need

## Abstract

The dominant sequence transduction models are based on complex recurrent or
convolutional neural networks. We propose a new architecture, the Transformer,
based solely on attention mechanisms, dispensing with recurrence and convolutions
entirely.

## Key Claims

1. Self-attention can replace recurrence for sequence modeling.
2. Multi-head attention allows the model to attend to information from different
   representation subspaces.
3. Positional encoding is necessary because the model has no recurrence or convolution.

## Results

The Transformer achieves state-of-the-art results on WMT 2014 English-to-German
and English-to-French translation tasks.
