# Day 5 assessment · 20 marks

Each question carries two marks. Show your intermediate steps. Assume round-to-nearest, ties-to-even and gradual underflow unless specified.

1. Encode -6.625 in FP16. Derive the spacing to the next larger magnitude in its binade.
2. Predict the FP16 and BF16 results of converting 257 and 70000. Explain each rounding decision.
3. Classify 2^-14, 2^-20 and 2^-26 after conversion to FP16. What changes if subnormal outputs are flushed to zero?
4. Trace two FP16 reduction trees for [4096, 1, -4096, 1] that give different answers. Could a race-free GPU kernel produce either?
5. For FP32 a = 1 + 2^-14, b = 1 - 2^-14 and c = -1, derive the separately rounded and fused results. Count FLOPs in each.
6. A GEMM accumulator contains 4097 in FP32 and the bias is -4096. Compare casting to FP16 before adding the bias with adding in FP32 before the final FP16 cast.
7. Can a matrix multiply using TF32 produce a different result for X times the identity? Give an example and state the storage cost for a 1024 by 1024 FP32 X.
8. A gradient is 2^-28. Derive the smallest power-of-two scale that brings it into the normal FP16 range. What happens if another gradient is 8 under that scale?
9. For M=128 and N=K=4096, derive FLOPs, ideal traffic and intensity for FP16 inputs with FP32 output. Repeat with FP16 output. Assume no read of prior C.
10. A faster kernel disagrees with an FP64 reference. Design tests to distinguish input rounding, reduction order, output rounding and an indexing bug.
