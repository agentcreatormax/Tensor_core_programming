# Day 5 · Lesson 6 — Floating-point precision and mixed-precision GEMM

25 December 2026

## Goal

Trace a value from memory through a matrix multiply and back to memory. Identify every place rounding occurs, predict which errors survive higher precision accumulation and design a test for each prediction.

## Topics and examples

1. **Binary representation.** For normal values with f fraction bits, spacing on [2^e, 2^(e+1)) is 2^(e-f). Decode 13.25 as 1.10101 in binary times 2^3. In FP16 the fields are 0 | 10010 | 1010100000.
2. **Range and precision.** FP16 has 5 exponent and 10 fraction bits. BF16 uses 8 and 7. FP32 uses 8 and 23. Compare the values 100000 and 1.001 after conversion.
3. **Exceptional values.** FP16 has a maximum finite value of 65504, minimum positive normal of 2^-14 and minimum positive subnormal of 2^-24. Distinguish overflow, underflow, NaN and a small increment lost during addition.
4. **Parallel reduction.** Trace [2048, 1, -2048] in FP16 with two different trees. Include thread ownership, partial sums and the order in which blocks combine them.
5. **Fused multiply-add.** Separate operations round the product before adding. FMA rounds once after the addition. One FMA counts as two FLOPs. Compare PTX and SASS for the two versions.
6. **Mixed-precision GEMM.** Specify input storage, multiply precision, accumulator type and output storage separately. Follow a tile across the K loop. Casting before a bias addition may discard information that a fused epilogue can retain.
7. **TF32 and lower precision.** TF32 can use FP32 storage with reduced input precision. FP8 E4M3 and E5M2 trade precision for range. FP4 E2M1 makes scaling and outliers particularly important.
8. **Training.** Autocast selects precision by operation. Scale loss before backward, unscale before clipping and keep small optimizer updates in FP32. Diagnose the first nonfinite tensor.
9. **Performance.** Compute 2MNK FLOPs. For a cold ideal GEMM without reading old C, count MK, KN and MN elements at their respective byte widths. Account separately for cache reuse, spills, scales and intermediate tensors.
10. **Verification.** Compare a high-precision reference, a reference on rounded inputs and the actual output. Record absolute error, relative norm error, runtime and execution settings. Check nonfinite values separately.

## Recording outline

Explain the missing unit at 2048. Sketch a mixed-precision matrix multiply. Show how a change in reduction order or cast placement changes a result. Finish with one accuracy measurement and one performance prediction.

## References

- [GPU MODE Lecture 84 — Numerics and AI](https://www.youtube.com/watch?v=ua2NhlenIKo)
- [NVIDIA — Floating Point and IEEE 754](https://docs.nvidia.com/cuda/floating-point/index.html)
- [PyTorch — Numerical accuracy](https://docs.pytorch.org/docs/stable/notes/numerical_accuracy.html)
- [PyTorch — Mixed precision examples](https://docs.pytorch.org/docs/stable/notes/amp_examples.html)
- [NVIDIA Transformer Engine — FP8 scaling](https://docs.nvidia.com/deeplearning/transformer-engine/features/low_precision_training/fp8_current_scaling/fp8_current_scaling.html)

## Assessment and implementation

- [Conceptual assessment](questions/assessment.md)
- [Implementation tasks](implementation/implementation-tasks.md)
