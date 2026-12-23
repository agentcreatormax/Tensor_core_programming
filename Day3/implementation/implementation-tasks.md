# Day 3 — Lesson 4 Implementation Tasks

Prompts only. Implement independently and compare with reference results. GPU tasks can be deferred if hardware is unavailable.

## Task 1 — Two-layer MLP training (core)
Implement Linear -> ReLU -> Linear -> mean squared error using NumPy only. Derive manual backward, include bias-gradient reduction, and apply one SGD update. Use float64 and compare every parameter gradient and update against PyTorch using the same data and weights.

## Task 2 — Stable softmax and cross entropy (core)
Implement row-wise stable softmax, cross entropy with class-index targets, and logits gradients. Test ordinary and extreme logits; verify against torch.nn.functional.cross_entropy. Explain reduction axes and temporary storage.

## Task 3 — LayerNorm and RMSNorm (core)
Implement both forward operations from primitive PyTorch tensor operations without using built-in normalization. Use matching epsilon and affine parameters. Compare output and gradients with the built-in layers. Optional: derive manual VJPs and verify them.

## Task 4 — Convolution via im2col
Implement a small two-dimensional convolution/cross-correlation on NCHW input via patch extraction and GEMM. Support stride and padding. Compare with torch.nn.functional.conv2d on the same inputs. Report the patch matrix dimensions and memory overhead; test multiple input shapes.

## Task 5 — Naive scaled dot-product attention
Implement QK.T -> scaled stable softmax -> multiplication by V, without using the optimized attention operator. Support causal masking and multiple heads. Compare with PyTorch scaled_dot_product_attention on compatible inputs. Record score size and explain the storage cost.

## Task 6 — GPU profiling laboratory
Profile the MLP, normalization, and softmax on CUDA. Inspect kernel count, latency and allocated memory. Compare batch sizes 1, 8, 32 and 128 for a fixed weight matrix; compute achieved GFLOP/s using CUDA-event timing. Compare eager and torch.compile after warm-up. Document GPU, dtype, versions, numerical tolerances, and any compilation overhead separately. Optional: investigate AdamW foreach/fused variants if supported.

## Submission checklist
- [ ] MLP forward/backward verification
- [ ] Stable softmax and loss tests
- [ ] Normalization tests
- [ ] im2col convolution and tests
- [ ] Attention implementation and tests
- [ ] GPU profiling report (or mark deferred)
