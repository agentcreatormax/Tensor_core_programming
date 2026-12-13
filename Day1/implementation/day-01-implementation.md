# Day 1 — Implementation Tasks

**Date:** 2026-12-13  
**Module:** Deep Learning and PyTorch Internals  
**Lesson:** Tensors, Storage, Shapes, Strides, and Memory Layouts

Implement the tasks yourself. This file intentionally contains prompts and starter structure only; no solutions are included.

## Task 1 — Implement a miniature strided tensor

Using Python, implement a simplified tensor class that supports:

- Underlying one-dimensional storage.
- Arbitrary shape.
- Arbitrary strides.
- Storage offset.
- Multidimensional indexing.
- Transpose without copying storage.
- A check for standard row-major contiguity.

Start with this skeleton and complete it:

```python
class MyTensor:
    def __init__(self, storage, shape, stride, offset=0):
        self.storage = storage
        self.shape = shape
        self.stride = stride
        self.offset = offset

    def __getitem__(self, index):
        # TODO: Calculate the storage index.
        pass

    def transpose(self, dim0, dim1):
        # TODO: Return a tensor with swapped shape
        # and stride metadata. Do not copy storage.
        pass

    def is_contiguous(self):
        # TODO: Check standard row-major contiguity.
        pass
```

### Required tests

```python
A = MyTensor(
    storage=list(range(12)),
    shape=(3, 4),
    stride=(4, 1)
)

# Expected checks to verify:
# A[2, 3] should refer to element 11.
# B = A.transpose(0, 1) should have shape (4, 3).
# B[3, 2] should refer to element 11.
# A and B should share the same storage object.
# A should be contiguous; B should not be.
```

### Extensions

- Implement slicing with start and stop values.
- Correctly update the storage offset after slicing.
- Implement `expand()` using zero strides.
- Implement `contiguous()` so that it creates a new storage allocation in logical iteration order.
- Add tests for tensors with non-zero storage offsets and non-contiguous layouts.

## Task 2 — Benchmark contiguous and non-contiguous tensor operations

Use a CUDA-enabled PyTorch installation, if available.

Create a large matrix and its transpose. Measure:

1. The cost of materializing the original contiguous tensor.
2. The cost of materializing its non-contiguous transpose.
3. The execution time of a reduction on the transposed view.
4. The execution time of the same reduction on a contiguous copy.

Requirements:

- Warm up each operation.
- Use CUDA events for timing.
- Synchronize correctly.
- Run multiple iterations.
- Report average latency.
- Record GPU model, PyTorch version, CUDA version, tensor shape, and dtype.
- Explain why the timings differ. Do not assume the contiguous version must always be faster.

## Task 3 — Inspect tensor metadata

Write a short Python script that creates and inspects each of the following:

- A contiguous 2D tensor.
- Its transpose.
- A sliced tensor such as `A[:, ::2]`.
- An expanded tensor.
- A cloned tensor.
- A channels-last 4D tensor.

For each tensor, print:

- Shape
- Strides
- Storage offset
- Dtype
- Device
- Number of logical elements
- Element size
- Contiguity in the default format
- Storage pointer
- Data pointer

Explain which tensors share storage and which allocate new storage.

## Submission checklist

- [ ] Miniature tensor class and tests
- [ ] Benchmark script and measured results
- [ ] Tensor metadata inspection script
- [ ] Short explanation of the implementation decisions and observations
