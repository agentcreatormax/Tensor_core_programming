# Day 3 — Lesson 4: Deep Learning from a Systems Perspective

**Date:** 23 December 2026  
**Module:** Deep Learning and PyTorch Internals

## Topics and subtopics

### 1. Linear layers and MLPs
- PyTorch weight layout and affine transformation: X @ W.T + b.
- Parameter counts, tensor shapes, forward and backward GEMM FLOPs.
- Bias gradients and broadcast reductions.
- GEMV versus GEMM; batching, reuse and arithmetic intensity.
- Forward pass, backward pass and optimizer update.

### 2. Activation functions and loss
- Why nonlinear activations are needed.
- ReLU, sigmoid, GELU and SiLU.
- Elementwise workloads and GEMM epilogue fusion.
- Stable softmax, log-sum-exp and cross entropy.
- Softmax/cross entropy backward and reduction workloads.

### 3. Normalization
- BatchNorm, LayerNorm and RMSNorm; reduction axes.
- Affine parameters, epsilon, training versus evaluation behavior.
- Row-wise reductions, numerical stability and kernel fusion.

### 4. CNNs and convolution
- Cross-correlation, stride, padding, channels, output dimensions.
- Convolution as matrix multiplication through patch extraction.
- Explicit im2col versus implicit GEMM and data movement.
- Convolution FLOP count and NCHW/channels-last considerations.

### 5. Transformers and GPU workloads
- Q, K, V projections; attention score matrix and output shapes.
- Attention, softmax, residuals and MLP blocks.
- Quadratic attention storage in a naive implementation.
- Prefill versus token decoding and weight reuse (preview).

### 6. Training and optimization
- SGD, momentum and AdamW; optimizer state memory and bandwidth.
- Parameters, gradients, saved activations and temporary storage.
- Profile eager and compiled workloads; distinguish compute, memory and launch limits.
- Connections to cuBLAS, cuDNN, CUTLASS, CuTe DSL, cuTile and Triton.

## References

- [GPU MODE lecture repository](https://github.com/gpu-mode/lectures)
- [GPU MODE Lecture 9 — Reductions](https://www.youtube.com/watch?v=09wntC6BT5o)
- [GPU MODE Lecture 28 — Liger Kernel](https://www.youtube.com/watch?v=gWble4FreV4) (RMSNorm and fused linear cross entropy sections)
- GPU MODE Lecture 6 — Optimizing PyTorch Optimizers (slides linked in lecture repository).
- [NVIDIA Matrix Multiplication Background](https://docs.nvidia.com/deeplearning/performance/dl-performance-matrix-multiplication/)
- [PyTorch Linear](https://docs.pytorch.org/docs/stable/generated/torch.nn.Linear.html)
- [PyTorch Conv2d](https://docs.pytorch.org/docs/stable/generated/torch.nn.Conv2d.html)
- [PyTorch LayerNorm](https://docs.pytorch.org/docs/stable/generated/torch.nn.LayerNorm.html)
- [PyTorch RMSNorm](https://docs.pytorch.org/docs/stable/generated/torch.nn.RMSNorm.html)
- [PyTorch CrossEntropyLoss](https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html)

## Assessment and implementation

- [Conceptual questions](questions/assessment.md)
- [Implementation tasks](implementation/implementation-tasks.md)
