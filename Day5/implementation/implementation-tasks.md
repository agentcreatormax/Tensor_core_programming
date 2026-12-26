# Day 5 implementation tasks

Submit source, predictions, observed results and explanations. Record framework version, device and precision settings. Label simulated results clearly.

## CPU or CUDA

1. Build a PyTorch table of adjacent representable numbers near powers of two for FP16, BF16 and FP32. Check your predictions on both sides of each boundary.
2. Write serial and pairwise dot products with explicit rounding at each step. Sweep K and test positive, alternating-sign and cancellation-heavy inputs. Compare against FP64.
3. Compare full-precision and rounded-input references for a matrix multiply. Measure maximum absolute error and relative Frobenius error. Include a zero-reference case.
4. Simulate a scaled low-precision tensor with one outlier. Compare one scale per tensor against one per group of 16 values. Account for the bytes used by the scales.

## CUDA

5. Write CUDA C++ kernels for fused and separately rounded FP32 multiply-add. Inspect generated PTX and SASS. Demonstrate one input where outputs differ and one where they agree.
6. Benchmark PyTorch GEMMs for M in {1, 128, 1024}, N=K=4096. Use supported dtypes only. Warm up, time with CUDA events, synchronize and report median latency, TFLOP/s and error. State the TF32 policy. Keep reference computation outside timed regions.
7. Train a small linear model for several steps with FP32 and FP16 AMP from identical initial weights and data. Record gradient norms after unscaling, scale changes and any nonfinite values. Compare with BF16 if supported.
