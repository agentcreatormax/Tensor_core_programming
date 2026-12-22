# Day 2 — Conceptual Assessment (Lessons 2 and 3)

## Lesson 2 — PyTorch Execution Internals

## Q1. End-to-end execution
For `C = A + B`, where A and B are CUDA tensors, describe the path from the Python expression to GPU execution. Explain each layer's responsibility.

## Q2. ATen and backend dispatch
What is ATen? What does the dispatcher do? What information helps it select an implementation? Why is this more scalable than checking the device inside every operator?

## Q3. Autograd and dispatch keys
Compare `A + B` when CUDA inputs have `requires_grad=False` and when both have `requires_grad=True`. Explain the autograd dispatch layer and redispatching to CUDA.

## Q4. TensorIterator and broadcasting
Given A with shape `(2, 3)` and B with shape `(1, 3)`, both on CUDA:
1. Find the output shape.
2. Give B's broadcasted strides.
3. For flattened output index i from 0 to 5, derive the offsets used for A and B.
4. Explain why B need not be physically replicated.

## Q5. Kernel launch configuration
A CUDA operation processes 1,000,000 elements with a conceptual block size of 256 threads:
1. How many blocks are required?
2. Give the linear thread-index formula.
3. Why is a bounds check required?
4. Does one block permanently correspond to one SM?

## Q6. Asynchronous execution
For `C = A + B; print("done")`, with CUDA tensors:
1. Does printing "done" guarantee completion?
2. What does asynchronous launch mean?
3. Why are operations in one stream ordered?
4. Give two ways to wait for GPU work.

## Q7. Multiple streams
Stream s1 produces B and stream s2 consumes B:
1. Why is an explicit dependency needed?
2. What does `s2.wait_stream(s1)` guarantee?
3. What does `B.record_stream(s2)` address?
4. Distinguish execution ordering from memory lifetime.

## Q8. Profiling and compilation
For `Y = torch.relu(A + B)`:
1. Why can eager execution use multiple kernels?
2. What intermediate memory traffic can result?
3. How can `torch.compile` potentially improve it?
4. Why warm up before steady-state timing?
5. Why use CUDA events rather than unsynchronized wall-clock timing?

---

## Lesson 3 — Autograd and Backpropagation

### Q1. Branching graph
For x = 2, a = x*x, b = 3*a, c = a*a, and y = b+c, draw the forward DAG. Calculate every intermediate value and propagate incoming gradients backward. Explain why a must receive both contributions.

### Q2. Forward vs reverse-mode AD
A differentiable function has 100,000 inputs and two outputs. Compare the number of basis-direction sweeps required to construct the full Jacobian using forward and reverse modes. Explain JVP and VJP, including their dimensions.

### Q3. Non-scalar backward
Let x = [2, 3] and y = [x[0]**2+x[1], x[0]*x[1]]. Derive the Jacobian and calculate x.grad when calling y.backward(torch.tensor([2., -1.])). Why does y.backward() without an argument fail?

### Q4. Matrix multiplication backward
A has shape (128, 256), B has shape (256, 512), and C = A @ B. Given incoming gradient G, derive the formulas and shapes for dA and dB. Estimate total forward and backward FLOPs when both gradients are required. Explain how this relates to Tensor Cores and transposed layouts.

### Q5. Broadcasting backward
A has shape (2,3), b has shape (3,), and C = A*b. Given A = [[1,2,3],[4,5,6]], b = [2,3,4], and incoming G = [[1,1,1],[2,2,2]], derive dA and db. Explain why a reduction is necessary.

### Q6. Leaf tensors and accumulation
Given x = torch.tensor(3., requires_grad=True), y = x*2, and z = y*y, identify leaf tensors, grad_fn and gradients before and after z.backward(). Then rebuild y and z from the same x and call backward again without clearing x.grad. What happens? How could you retain y.grad?

### Q7. Graph retention and gradient modes
Explain the differences among retain_graph=True, create_graph=True, detach(), no_grad(), inference_mode() and model.eval(). Which settings are appropriate for inference, and which enable higher-order derivatives?

### Q8. Saved tensors and in-place updates
Suppose x requires gradients and y = x*x. Explain why changing x in-place under no_grad() before y.backward() can cause an error. Explain version counters and the difference between detaching and cloning storage.

### Q9. Activation checkpointing
A training workload retains 12 activations of 64 MiB each. In a simplified scheme, three activations are retained and the others recomputed. Estimate the reduction in retained activation storage, explain why actual peak memory differs, and describe compute/memory tradeoffs.

### Q10. GPU execution and compilation
Explain how the host autograd engine schedules backward GPU operations. What role do CUDA streams play? How can AOTAutograd and a GPU compiler optimize forward and backward computations? Distinguish graph capture from actual gradient evaluation.
