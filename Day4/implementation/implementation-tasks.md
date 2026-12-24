# Day 4 — Lesson 5 Implementation Tasks

Prompts only; no solutions. CUDA experiments require a compatible GPU and toolkit. Record hardware, compute capability, toolkit, compiler flags, data type, warm-up, repetitions and correctness. Do not report simulated data as measured.

## Task 1 — Device and occupancy inspector (core)
Write a CUDA C++ program that uses device properties and function attributes to print SM count, warp size, max threads/SM, registers/SM, shared memory/SM and compiled registers/thread. Use cudaOccupancyMaxActiveBlocksPerMultiprocessor for 64, 128, 256, 512 and eligible 1024 thread blocks. Compare predicted occupancy with a simplified handwritten estimate. Discuss allocation granularity.

## Task 2 — Warp divergence and partial warps
Implement a deterministic arithmetic kernel with uniform branches at warp granularity and another with lane-level divergence. Keep useful work comparable, confirm compiler did not remove the branch or change the workload, and compare time using CUDA events. Try 100, 128 and 256 threads per block. Inspect active-thread or branch-related metrics if profiler access allows.

## Task 3 — Latency versus throughput and ILP
Build kernels with dependent floating-point recurrence chains and multiple independent accumulators. Keep work observable and prevent dead-code elimination; ensure comparable arithmetic counts. Inspect generated SASS, register counts, elapsed time and instruction throughput. Explain dependency latency, ILP, register pressure and occupancy. Optionally use clock64 carefully for a microbenchmark; account for overhead and scheduling.

## Task 4 — Shared memory and bank conflicts
Implement transposed shared-memory tile access with leading dimensions 32 and 33. Ensure global access patterns and useful work are comparable, validate outputs, and measure bank-conflict metrics where available. Explain the mapping from word index to bank ID and the difference from global coalescing.

## Task 5 — PTX/SASS inspection
Compile a vector multiply-add kernel for your actual compute capability. Emit PTX, cubin and SASS, collect ptxas register and spill reports, and annotate the relevant arithmetic, addressing, predication and memory instructions. Explain why hardware instructions may differ from source and PTX, including fused multiply-add.

## Task 6 — Profile a kernel
If Nsight Compute is available, profile a large elementwise addition or reduction with multiple block sizes. Record latency, theoretical and achieved occupancy, active/eligible/issued warps, significant stall reasons, and memory/compute throughput. Explain why reducing one stall metric alone does not prove improvement. Compare correctness and timings.

## Submission checklist
- [ ] Device/occupancy inspector and calculations
- [ ] Divergence and partial-warp experiment
- [ ] ILP/latency experiment with SASS
- [ ] Shared-memory bank-conflict experiment
- [ ] PTX/SASS annotations
- [ ] Profiling results (or mark deferred)
