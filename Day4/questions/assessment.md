# Day 4 — Lesson 5 Conceptual Assessment

Answer with precise calculations and explanations. Assume a simplified machine when specified; do not treat illustrative latencies as measured hardware facts.

## Q1 — Grid, blocks, warps and SMs
A kernel launches 1000 blocks with 256 threads per block. Calculate total threads and warps. Explain the differences between a thread block, a warp, a warp scheduler and an SM. Does a CUDA thread own a CUDA core permanently?

## Q2 — Partial warps and divergence
For a block of 100 threads, calculate warp count and inactive lanes in the final warp. A full warp executes a branch whose two paths contain four and six instructions, with 16 lanes taking each path. Under simple serialized-path execution, calculate useful lane-instructions, available lane-instruction slots, and their ratio. Explain why independent thread scheduling does not eliminate divergence costs.

## Q3 — Latency and throughput
Consider an ideal single warp scheduler that issues at most one instruction each cycle, with dependent arithmetic latency of four cycles. Compare one, two and four independent resident warps executing chains of dependent instructions. Give an issue timeline and estimate maximum issue-slot utilization in each case. Distinguish latency from throughput.

## Q4 — Scoreboarding and ILP
Given r1=load(A[i]), r2=r1*2, r3=load(B[i]), r4=r3+1, out[i]=r2+r4, draw the dependency graph. Explain how hardware scoreboarding and compiler scheduling help avoid reading unavailable values. How could independent loads help?

## Q5 — Resource-limited occupancy
Assume CC 8.6-style limits of 1536 threads, 48 warps, 16 blocks, 65536 32-bit registers, and 100 KiB shared memory per SM. A kernel uses 256 threads/block, 64 registers/thread and 32 KiB shared memory/block. Ignoring allocation rounding and reserved memory, derive resource-specific block limits, limiting resource, resident warps, and theoretical occupancy.

## Q6 — Occupancy tradeoff
Using the simplified Q5 SM, compare 128 and 256 threads/block with 32 registers/thread and 16 KiB shared memory/block. Derive resident blocks and occupancy. Explain why the configuration with higher occupancy might still be slower.

## Q7 — Registers and spilling
Explain why register tiling can increase reuse and instruction-level parallelism, but too much per-thread register usage reduces occupancy and may cause spilling. Where can spilled values reside? Why is forcing a lower register cap not automatically beneficial?

## Q8 — Bank conflicts and coalescing
Assume 32 shared-memory banks, 4-byte bank width, and an aligned 32x32 FP32 tile in row-major layout. For a full warp reading tile[lane][0], give bank IDs and conflict degree. Compare with tile[lane][0] after padding the leading dimension to 33. Distinguish shared-memory bank conflicts from global memory coalescing.

## Q9 — PTX and SASS
Explain the CUDA source -> PTX -> native machine code pipeline. Distinguish virtual registers from physical registers. Describe how you would inspect a compiled kernel's SASS, register usage, loads/stores, and floating-point instructions.

## Q10 — Profiling
A kernel achieves 85% theoretical occupancy but only a small number of eligible warps per scheduler, with significant long-scoreboard stalls. Explain why high occupancy does not guarantee throughput, what long-scoreboard stalls may indicate, and how to test hypotheses before making a code change.
