# Day 3 — Lesson 4 Conceptual Assessment

Answer with precise shapes, calculations and systems reasoning. Assume ordinary dense tensors; count each multiply-accumulate as two FLOPs.

## Q1 — Linear layer
For a PyTorch Linear(1024, 4096) with input shape (32, 1024), derive weight, bias and output shapes, parameter count including bias, FP16 weight storage, and forward GEMM FLOPs. Why needn't the weight transpose be materialized?

## Q2 — Training a linear layer
For Y = X @ W.T + b, derive dX, dW and db given incoming gradient G. Give all shapes using Q1 dimensions, and estimate total forward and backward GEMM FLOPs if both input and weight gradients are needed.

## Q3 — GEMV versus GEMM
For FP16 GEMM with K=N=4096, compare M=1 and M=128. Compute FLOPs, ideal bytes (read each input once and write output once) and arithmetic intensity. Explain why batch size matters.

## Q4 — Fusion
For Z = X @ W.T, Y = relu(Z + b), count logical intermediate read/write traffic for a separate bias kernel and ReLU kernel versus a fused epilogue, assuming FP32 tensors and M*N output elements. Ignore weight/input traffic and bias reads for this comparison. Explain possible tradeoffs.

## Q5 — Softmax and cross entropy
For logits [1000, 1001, 1002], derive a numerically stable softmax and loss for target class index 2. Derive gradients with respect to logits for a single example. Why do reduction kernels matter?

## Q6 — Normalization
Given a (2, 3) tensor [[1,2,3],[4,5,6]], explain which axes BatchNorm1d(3), LayerNorm(3), and RMSNorm(3) reduce over. Compute the normalized values for the first row under LayerNorm and RMSNorm using unit scale, zero bias and epsilon approaching zero.

## Q7 — Convolution
Input NCHW=(4,3,32,32), Conv2d(3,16,kernel_size=3,stride=2,padding=1). Find the output shape, parameter count including bias, equivalent im2col GEMM shapes, and forward FLOPs excluding bias. Explain why implicit GEMM may save memory.

## Q8 — Attention
For B=2, S=128, H=8, D=64, find Q/K/V, attention score and output shapes. Count score elements and estimate score storage in FP16 if materialized. How do the score and weighted-value GEMMs scale with sequence length?

## Q9 — Optimizer workload
A model has 100 million FP32 parameters, FP32 gradients and AdamW moments. Estimate the combined parameter, gradient and two moment-buffer storage, excluding activations and temporaries. Why may optimizer updates be memory-bandwidth limited? How could multi-tensor batching or fusion help?

## Q10 — Bottleneck analysis
Classify linear/GEMM, ReLU, softmax, RMSNorm, embedding lookup and AdamW by their dominant compute/memory access patterns. Explain why adding Tensor Cores cannot speed up every operation. Discuss what profiling evidence would confirm or disprove your hypotheses.
