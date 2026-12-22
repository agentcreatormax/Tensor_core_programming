# Day 2 — Implementation Tasks (Lessons 2 and 3)

## Lesson 2 — PyTorch Execution Internals

Implement these tasks yourself. No solutions are included.

## Task 1 — Inspect CPU and CUDA execution
Write a script that performs addition, multiplication, ReLU and reduction on CPU and CUDA. Record input/output shapes, dtypes, devices and `requires_grad` state. Explain what changes in the execution path.

## Task 2 — Build a TensorIterator-style offset simulator
Implement a Python function that accepts output shape, input shapes and input strides, then calculates each input's storage offset for every flattened output index. Support broadcasting and zero strides. Test equal-shaped, broadcasted, transposed and sliced tensors. Do not use PyTorch's internal TensorIterator.

## Task 3 — Benchmark asynchronous execution
For several CUDA tensor sizes, compare Python wall-clock timing without synchronization, wall-clock timing with `torch.cuda.synchronize()`, and CUDA event timing. Warm up first, repeat measurements, report GPU/PyTorch versions and explain CPU submission time versus GPU execution time.

## Task 4 — Inspect with torch.profiler
Profile `torch.relu(A + B)` with CPU and CUDA activities and shape recording. Report operator names, visible CUDA kernel names, call counts, CPU time and CUDA time.

## Task 5 — Multiple CUDA streams
Create two streams, submit independent work, then create a producer-consumer dependency. Use stream waiting and tensor lifetime tracking where needed. Verify against a single-stream reference and explain the distinction between ordering and allocator lifetime.

## Task 6 — Eager versus compiled execution
Benchmark the same `torch.relu(A + B)` function eagerly and with `torch.compile`. Record compilation/warm-up separately from steady-state latency, kernel launches, intermediate allocations if observable, and correctness. Explain when compilation helps or does not help.

## Submission checklist
- [ ] CPU/CUDA inspection script
- [ ] TensorIterator-style offset simulator and tests
- [ ] Timing benchmark
- [ ] Profiler report
- [ ] Multi-stream experiment
- [ ] Eager-versus-compiled benchmark
- [ ] Written observations

---

## Lesson 3 — Implementation Tasks (no solutions)

### Task 1 — Miniature scalar autograd engine (core)
Implement a Value class using Python only, with data, grad, parent nodes and a local backward callback. Support addition, multiplication, powers, ReLU, and scalar constants. Construct a reverse topological traversal, seed the output gradient and accumulate contributions using +=. Test shared subgraphs and repeated use of the same operand. Compare with PyTorch on freshly constructed graphs. Do not read the Micrograd implementation until you have attempted this independently.

### Task 2 — Manual tensor backward (core)
Implement a two-layer network using only NumPy operations and manually derived gradients: X @ W1 + b1, ReLU, H @ W2 + b2, and mean squared error. Compare all parameter gradients against PyTorch autograd in float64. Include bias broadcasting and reduction. Run one SGD step and report the loss change.

### Task 3 — Custom autograd Function
Implement a custom elementwise activation f(x)=x*sigmoid(x) using torch.autograd.Function. Save only necessary tensors with save_for_backward, implement the VJP in backward, and validate using torch.autograd.gradcheck with double precision. Compare against the ordinary PyTorch expression. No custom CUDA kernel required yet.

### Task 4 — Inspect autograd state
Demonstrate leaf/non-leaf tensors, retain_grad(), gradient accumulation, autograd.grad(), detach() and clone(), and version-counter errors from in-place modification. Test no_grad(), inference_mode() and model.eval() separately. Explain each observed result.

### Task 5 — Profile training and checkpointing (optional GPU extension)
Profile forward and backward of a small multilayer network with torch.profiler. Identify GEMMs and reduction kernels where visible. Compare baseline with checkpoint(..., use_reentrant=False), using identical weights and inputs. Record allocated peak CUDA memory, elapsed GPU time, correctness, GPU/software versions and warm-up methodology. Optionally compare compiled training after compilation warm-up. Avoid claiming a fixed speedup or memory saving without measurements.

### Submission
- [ ] Scalar autograd engine and tests
- [ ] NumPy network and gradient comparisons
- [ ] Custom Function and gradcheck
- [ ] Autograd state experiments
- [ ] Optional GPU profiling/checkpointing results
