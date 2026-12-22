# Day 2 — PyTorch Execution Internals, Autograd and Backpropagation

**Date:** 14 December 2026  
**Module:** Deep Learning and PyTorch Internals

## Lesson 2 — PyTorch Execution Internals

### Topics and subtopics

### 1. Python frontend and ATen
- `Tensor.__add__()` versus `torch.add()`.
- Python bindings and generated operator wrappers.
- Python-to-C++ transition.
- ATen operator schemas such as `aten::add.Tensor`.
- ATen, C10 and native operator implementations.

### 2. PyTorch Dispatcher
- Why a central dispatcher is needed.
- Dispatch keys and dispatch key sets.
- CPU versus CUDA backend dispatch.
- Autograd dispatch and redispatch.
- Autocast and execution modes.
- Operator schemas versus backend implementations.
- `TORCH_LIBRARY` and `TORCH_LIBRARY_IMPL`.

### 3. TensorIterator
- Purpose and construction of TensorIterator.
- Broadcasting and zero-stride operands.
- Dtype promotion and output handling.
- Stride-aware iteration over non-contiguous tensors.
- Dimension reordering and coalescing.
- TensorIterator and CUDA elementwise loops.
- What TensorIterator does and does not do.

### 4. CUDA backend and kernel launch
- CUDA backend selection.
- `gpu_kernel()` and CUDA elementwise kernel infrastructure.
- Kernel arguments: pointers, sizes, strides and offsets.
- Grid, block and thread configuration.
- Linear indexing and bounds checking.
- GPU block scheduling onto SMs.
- CPU launch work versus GPU execution.

### 5. CUDA streams and asynchronous execution
- CUDA streams, current stream and default stream.
- Intra-stream ordering.
- Independent work across multiple streams.
- Cross-stream dependencies with `wait_stream()`.
- Tensor lifetime tracking with `record_stream()`.
- Synchronization and asynchronous error reporting.

### 6. Benchmarking and profiling
- Unsynchronized wall-clock timing pitfalls.
- CUDA events and `torch.cuda.synchronize()`.
- CPU launch overhead versus GPU execution time.
- `torch.profiler` and kernel inspection.
- Introduction to Nsight Systems and Nsight Compute.

### 7. Compiler connection
- Eager execution and multiple kernel launches.
- Intermediate tensor materialization.
- Kernel fusion.
- Introduction to `torch.compile`, TorchDynamo and TorchInductor.

## References used today
- [PyTorch Dispatcher DevLog](https://docs.pytorch.org/devlogs/dispatcher/2026-04-16-how-does-the-dispatcher-work/)
- [TensorIterator.h](https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/TensorIterator.h)
- [CUDALoops.cuh](https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/native/cuda/CUDALoops.cuh)
- [BinaryOps.cpp](https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/native/BinaryOps.cpp)
- [CUDA semantics](https://docs.pytorch.org/docs/main/notes/cuda.html)
- [Custom C++ and CUDA Operators](https://docs.pytorch.org/tutorials/advanced/cpp_custom_ops.html)

## Lesson 3 — Automatic Differentiation, Computational Graphs and Backpropagation

### 1. Differentiation fundamentals
- Gradients, loss functions and parameter updates.
- Manual, numerical, symbolic and automatic differentiation.
- Forward-mode and reverse-mode AD; JVPs and VJPs.
- Jacobians, incoming gradients and scalar versus non-scalar outputs.

### 2. Computational graphs and autograd engine
- Dynamic DAG construction, backward nodes and saved values.
- Chain rule, gradient contributions and branching graphs.
- Dependency tracking, reverse topological ordering and ready queues.
- Host-side graph objects versus device-side tensor storage.
- Leaf and non-leaf tensors, `grad_fn`, `requires_grad`, `retain_grad()`.
- Gradient accumulation across calls; `zero_grad(set_to_none=True)`.
- `backward()`, `autograd.grad()`, `retain_graph` and `create_graph`.

### 3. Tensor differentiation rules
- Backward rules for addition, multiplication, ReLU and reduction.
- GEMM backward: gradients with respect to both operands, transpose layouts and FLOP counts.
- Broadcasting backward as reduction; summation backward as broadcasting.
- Tensor Core acceleration of forward and backward matrix operations.

### 4. Memory management and inference
- Saved tensors and activation lifetimes.
- Aliasing, in-place operations and version counters.
- `detach()`, `torch.no_grad()`, `torch.inference_mode()` and `model.eval()`.
- Activation checkpointing: recomputation versus memory consumption.

### 5. Custom differentiation and compiler connection
- Implementing a miniature scalar reverse-mode engine.
- `torch.autograd.Function`, `save_for_backward`, and `gradcheck`.
- Profiling forward and backward kernels and memory.
- CUDA stream semantics in backward execution.
- AOTAutograd and forward/backward compilation.

### Lesson 3 references
- [Autograd mechanics](https://docs.pytorch.org/docs/stable/notes/autograd.html)
- [Autograd engine source](https://github.com/pytorch/pytorch/blob/main/torch/csrc/autograd/engine.cpp)
- [Leaf and non-leaf tensors](https://docs.pytorch.org/tutorials/beginner/understanding_leaf_vs_nonleaf_tutorial.html)
- [Forward-mode JVP](https://docs.pytorch.org/docs/stable/generated/torch.func.jvp.html)
- [Activation checkpointing](https://docs.pytorch.org/docs/stable/checkpoint.html)
- [Gradcheck mechanics](https://docs.pytorch.org/docs/stable/notes/gradcheck.html)
- [Micrograd — study after attempting your own engine](https://github.com/karpathy/micrograd)
- [GPU MODE lectures — Lecture 1 profiling practice](https://github.com/gpu-mode/lectures)
- [PyTorch compiler FAQ](https://docs.pytorch.org/docs/main/user_guide/torch_compiler/torch.compiler_faq.html)

## Assessment and implementation
- [Conceptual questions](questions/assessment.md)
- [Implementation tasks](implementation/implementation-tasks.md)
