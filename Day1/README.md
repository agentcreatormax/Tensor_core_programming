# GPU Systems, Tensor Core Programming & Compiler Engineering

### Day 1 — 2026-12-13

**Module:** Deep Learning and PyTorch Internals  
**Lesson:** Tensors, Storage, Shapes, Strides, and Memory Layouts

#### Topics covered
- What tensors are and how multidimensional tensors map onto linear memory.
- Tensor storage and metadata: shape, stride, storage offset, dtype, device, and layout.
- PyTorch tensor representation and the role of `TensorImpl` and storage.
- Stride calculation and multidimensional element-address calculation.
- Row-major and column-major layouts.
- Transpose, slicing, storage offsets, and shared storage.
- Contiguous and non-contiguous tensors.
- `view()`, `reshape()`, `permute()`, `transpose()`, `contiguous()`, and `clone()`.
- Stride compatibility when merging dimensions with `view()`.
- Broadcasting, zero strides, and aliasing with `expand()`.
- NumPy versus PyTorch stride conventions.
- GPU memory coalescing and warp access patterns.
- NCHW and NHWC layouts.
- Transformer tensor reshaping and attention-head layouts.
- How tensor layouts connect to CuTe layout algebra and tile-based GPU programming.

#### Exercises and assessment
- Conceptual assessment: [`questions/day-01-assessment.md`](questions/day-01-assessment.md)
- Implementation tasks: [`implementation/day-01-implementation.md`](implementation/day-01-implementation.md)

