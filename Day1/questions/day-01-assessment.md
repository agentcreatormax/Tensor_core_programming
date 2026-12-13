# Day 1 — Conceptual Assessment

**Date:** 2026-12-13  
**Module:** Deep Learning and PyTorch Internals  
**Lesson:** Tensors, Storage, Shapes, Strides, and Memory Layouts

Answer each question with your reasoning. Do not rely only on final values.

## Question 1 — Strides and element offset

A tensor has shape `(4, 5, 6, 7)` and is row-major contiguous.

1. What are its strides?
2. What is the element offset of `A[2, 3, 4, 5]`?

## Question 2 — Transpose and slicing

Given:

```python
A = torch.arange(24).reshape(4, 6)
B = A.T
C = B[1:5, 1:3]
```

Find the following properties of `C`:

1. Shape
2. Stride
3. Storage offset
4. Logical values
5. Whether it is contiguous

## Question 3 — View and stride compatibility

Given:

```python
A = torch.arange(24).reshape(4, 6)
B = A[:, ::2]
C = B.T
```

1. Will `B.view(12)` work?
2. Will `C.view(12)` work?
3. Explain using stride compatibility.

## Question 4 — Expand and zero strides

A tensor of shape `(1, 4096)` is expanded to `(1024, 4096)`.

1. What are its strides?
2. How many logical elements does it contain?
3. What is its actual storage requirement in FP32?
4. Why can in-place addition be problematic for an expanded tensor?

## Question 5 — GPU memory coalescing

A warp of 32 threads loads FP16 values from a 32-byte-aligned base address, with a stride of 4 elements between adjacent lanes.

1. How many 32-byte sectors are touched?
2. What is the sector utilization?

Show the address calculation.

## Question 6 — CUDA thread mapping for a transposed tensor

A row-major matrix `A` has shape `(1024, 2048)`. Let `B = A.T`.

You must implement a CUDA kernel that reads `B` with fully coalesced accesses without calling `contiguous()`.

How would you map thread indices to logical tensor coordinates? Explain the physical addresses accessed by adjacent warp lanes.

## Question 7 — Transformer tensor layout

`Q` has shape `(8, 512, 1024)`. Split its embedding dimension into 16 heads, each of size 64, and transpose it into shape `(8, 16, 512, 64)`.

1. Derive the strides after splitting the embedding dimension.
2. Derive the final strides after transposition.
3. Does the final tensor require data movement? Explain.

## Question 8 — Compiler transpose optimization

Suppose a compiler encounters a transpose followed by matrix multiplication.

1. Under which conditions can it eliminate the physical transpose?
2. Under which conditions could explicitly materializing a transpose actually be beneficial?

Discuss memory traffic, access patterns, reuse, and the cost of materialization.
