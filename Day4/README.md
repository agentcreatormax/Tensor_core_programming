# Day 4 — Lesson 5: GPU Microarchitecture in Depth

**Date:** 24 December 2026  
**Module:** GPU Architecture and Advanced CUDA

## Topics and subtopics

### 1. Execution model
- GPU, GPCs/SMs and hardware resource hierarchy.
- Warp schedulers, execution partitions, register files, arithmetic pipelines and load/store units.
- Thread block as a cooperation/resource unit; warp as an issue group.
- Resident, eligible, issued and stalled warps.
- SIMT, active masks, divergence and independent thread scheduling.

### 2. Instruction scheduling
- Instruction latency versus reciprocal throughput.
- Scoreboards and read-after-write dependencies.
- Thread-level and instruction-level parallelism; hiding latency with independent warps.
- Memory-level parallelism and pipeline utilization.
- Distinguishing warp switching from CPU context switching.

### 3. Resource limits and occupancy
- Warp rounding and theoretical occupancy.
- Maximum threads, blocks, warps, registers and shared memory per SM.
- Ampere CC 8.6 as an illustrative example; device-specific limits.
- Allocation granularity, register pressure and spilling.
- Block-size selection, occupancy versus utilization, tail effects.
- CUDA runtime occupancy APIs and launch configuration.

### 4. Memory hierarchy
- Register file, shared memory, L1, L2 and device DRAM.
- Global memory coalescing and alignment; shared-memory bank conflicts and broadcasts.
- Local memory spills and caches.
- Synchronization scope, barriers and eligible warp availability.
- Data reuse, tiling and arithmetic intensity as prerequisites for GEMM.

### 5. GPU compiler and tools
- CUDA source, PTX virtual ISA, ptxas and native SASS.
- Inspecting FP32 FMA, address calculation, loads/stores, predicate and branch instructions.
- Reading register/spill usage with nvcc -Xptxas=-v.
- Disassembling kernels with cuobjdump and nvdisasm.
- Nsight Compute: launch statistics, achieved occupancy, scheduler statistics, warp stalls, memory and compute throughput.
- Connections to Tensor Core instructions, CUTLASS, CuTe DSL, cuTile and compilers.

## References

- [GPU MODE Lecture 4 — Compute and Memory Basics](https://www.youtube.com/watch?v=lTmYrKwjSOU)
- [GPU MODE Lecture 37 — Introduction to SASS & GPU Microarchitecture](https://www.youtube.com/watch?v=we3i5VuoPWk)
- [GPU MODE lecture repository](https://github.com/gpu-mode/lectures)
- [CUDA Programming Guide](https://docs.nvidia.com/cuda/cuda-programming-guide/)
- [CUDA C++ Best Practices Guide](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/)
- [Ampere Tuning Guide](https://docs.nvidia.com/cuda/ampere-tuning-guide/index.html)
- [CUDA Binary Utilities](https://docs.nvidia.com/cuda/cuda-binary-utilities/)
- [Nsight Compute Profiling Guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/)

## Assessment and implementation
- [Conceptual assessment](questions/assessment.md)
- [Implementation tasks](implementation/implementation-tasks.md)
