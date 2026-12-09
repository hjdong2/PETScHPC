# Parallel 2D Poisson solver with PETSc 

PETScHPC solves a Poisson equation $-\Delta u = f$ on $\Omega = (0, 1)^2$ with boundary condition $u = 0$ on $\partial\Omega$
by 5-point stencil central difference method.
It is a C++17 code that uses PETSc for the distributed grid (DMDA), sparse matrix assembly and Krylov solvers (KSP).
The solver is verified with a manufactured solution and the error drops by a 
factor of 4.00 each time mesh size $h$ is halved $(O(h^2))$.
The solver runs in parallel with MPI plus PETSc DMDA domain decomposition, and the 
results show identical error ($5.02e-5$ at $129 \times 129$) on 1 and 4 processes.

## Problem and method

### Problem and the manufactured solution
- $-\Delta u = f \quad \text{ in } \Omega = (0, 1)^2, \qquad u = 0 \text{ on } \partial\Omega$
with $f = 2 \pi^2 \sin(\pi x) \sin(\pi y).$
- The manufactured (exact) solution is $u = \sin(\pi x) \sin(\pi y)$,
the manufactured solution vanishes on the boundary, which fits the boundary condition exactly.

### Discretization
- The mesh/grid: $M \times M$ points including the boundary with mesh size $h = 1/ (M - 1)$.
- 5-point stencil scheme
$-\frac{u_{i+1, j} - 2u_{i,j} + u_{i-1, j} + u_{i, j+1} - 2u_{i,j} + u_{i, j-1}}{h^2} = f_{i, j} $

### Boundary condition treatment
- All points on the boundary, i.e., $i = 0$, or $i = M - 1$, $j = 0$, or $j = M - 1$, are given an identity row (1 on the diagonal, right-hand side 0), which enforces $u_{i, j} = 0$ (Dirichlet BC).
- For interior points that have a boundary point as a neighbor, the boundary neighbor's entry is left out of the row, so the row has fewer than 5 entries. The neighbor's value is known to be 0, so its term in the stencil is 0.
- The boundary columns are left out of the interior rows, so the matrix $A$ to solve the final linear system $Ax = b$ is SPD (symmetric positive definite). This allows us to use Conjugate Gradient (CG) method, `-ksp_type cg`, which is the natural Krylov solver for SPD systems.

### Parallel implementation
- PETSc DMDA splits the mesh into blocks, one per MPI process, and each process assembles only the rows it owns.
- Rows and columns are set with mesh indices (`MatSetValuesStencil`).
- Solved with Krylov linear solver (KSP), with the solver and preconditioner chosen at the run time (`-ksp_type`, `-pc_type`).

## Build
- PETSc 3.26.0 built with MPI (e.g. configured with `--download-mpich`)
- CMake >= 3.20
- A C++17 compiler
- `pkg-config`

```bash
git clone https://github.com/hjdong2/PETScHPC.git
cd PETScHPC
export PETSC_DIR=/path/to/petsc        # where PETSc is installed
export PETSC_ARCH=arch-linux-c-debug   # which PETSc build to use (yours may differ)
cmake -S . -B build                    # config: find PETSc, generate build files in build/
cmake --build build                    # compile and link the executables
```
This builds `build/poisson` (the solver) and two small learning examples (`build/hello` and `build/dmda`).

## Run
```bash
mpiexec -n 4 ./build/poisson -M 129 -ksp_type cg -ksp_rtol 1e-12
```
It means run a 129 $\times$ 129 grid using 4 processes with Conjugate Gradient (CG) method, and a tight tolerance (`-ksp_rtol 1e-12`).
The expected output should be
```
M= 129, h = 0.0078125, err= 5.02009e-05, its= 157, reason= CONVERGED_RTO
```
- If you get the same error, your build works correctly.
- `error` is the maximum norm difference between 
the computed and the exact solution.

## Results
```bash
for M in 5 9 17 33 65 129; do
  mpiexec -n 1 ./build/poisson -M $M -ksp_type cg -ksp_rtol 1e-12
done
```
The results are generated using above command, run 1 process, and change $M$ from 5 to 129.
**Convergence result**:

| M | h | err | ratio |
|---|---|---|---|
| 5 | 0.25 | 5.303e-2 | — |
| 9 | 0.125 | 1.295e-2 | 4.095 |
| 17 | 0.0625 | 3.219e-3 | 4.023 |
| 33 | 0.03125 | 8.036e-4 | 4.006 |
| 65 | 0.015625 | 2.008e-4 | 4.001 |
| 129 | 0.0078125 | 5.020e-5 | 4.000 |
- the ratio (error previous M / error current M) is 4, shows the method is second-order ($O(h^2)$)
- `-n 1` and `-n 4` give the same error ($5.02009e-05$ at $M = 129$)

## Solver comparison
CG with 4 preconditioners (none, Jacobi, ILU, GAMG), random right-hand side, `-ksp_rtol 1e-8`, 1 process, M from 65 to 1025, 
optimized PETSc build, best of 3 runs.

```bash
./scripts/run_week4.sh | tee results/week4.csv
python3 scripts/plot_week4.py
```
Iterations: none/Jacobi/ILU grow $\propto M$; GAMG stays almost constant

![CG iterations vs. grid size M](results/iterations.png)

Time: none/Jacobi/ILU grow $\propto N^{1.5}$; GAMG grows $\propto N$

![CG solver time vs. number of unknowns N](results/time.png)

At $M = 1025$ (about $10^6$ unknowns): 

| Preconditioner | Iterations | Time (s) | Speedup vs. none |
|---|---|---|---|
| none   | 3647 | 35.66 | 1.0x |
| Jacobi | 2944 | 30.76 | 1.2x |
| ILU    | 877  | 14.94 | 2.4x |
| GAMG   | 17  | 2.99 | 11.9x |

Laptop timings (Intel Core Ultra 7 155U); indicative only.

**Why:**
- **Iterations grow $\propto M$ for none/Jacobi/ILU.** The condition number of the 5-point Laplacian is $\kappa \approx 4/(\pi^2 h^2) \propto h^{-2}$, and CG needs $O(\sqrt{\kappa}) = O(1/h)$ iterations, so doubling $M$ doubles the iterations. Jacobi only rescales $A$ by a constant (same $\kappa$), and ILU lowers $\kappa$ by a constant factor (about 4× fewer iterations, same slope).
- **GAMG is optimal.** Its iteration count is almost independent of $h$ (11 → 17 while $N$ grows about 250×), so its time grows only $\propto N$. Its setup cost makes it the slowest method on the smallest grid, but it is the fastest from $N \approx 17{,}000$ on, and 11.9× faster than plain CG at $N \approx 10^6$.
- **Memory, not arithmetic, limits the simple methods.** Between $M = 257$ and $513$ their time grows faster than $N^{1.5}$: the matrix (about 16 MB) and vectors no longer fit in the 12 MB L3 cache, and the rate drops from about 4000 to 2400 Mflop/s. Sparse matrix-vector products are memory-bandwidth-bound.



## Parallel scaling (CRC cluster)

Strong and weak scaling of CG + GAMG on one node of Notre Dame's CRC cluster.
The solve scales almost ideally up to 8 processes; beyond that, both studies hit the same limit:
the node's memory bandwidth, shared by all cores, saturates.

**Setup**
- One node: 2 × AMD EPYC 7543 (2 × 32 cores, 2 NUMA domains, no hyperthreading)
- PETSc 3.24.1 (optimized build, Intel compilers, MPICH 4.3.2, 64-bit indices)
- CG + GAMG, `-ksp_rtol 1e-8 -ksp_norm_type unpreconditioned`, random right-hand side
  generated from the global grid index (the same linear system for every number of processes)
- Each case run 3 times, best time used; times from `-log_view` (`PCSetUp` = setup, `KSPSolve` = solve)
- Processes were not bound to cores

```bash
qsub jobs/poisson_strscaling.sh      # -> results/strong_<jobid>.csv
qsub jobs/poisson_weakscaling.sh     # -> results/weak_<jobid>.csv
cd scripts && python3 plot_strscaling.py && python3 plot_weakscaling.py
```

### Strong scaling (fixed problem: $M = 2049$, about $4.2 \times 10^6$ unknowns)

Speedup $S(p) = T(1)/T(p)$ and efficiency $E(p) = S(p)/p$:

![Strong scaling speedup](results/speedup.png)

![Strong scaling efficiency](results/efficiency.png)

| Processes | Solve time (s) | Solve efficiency | Setup efficiency | Total speedup |
|---|---|---|---|---|
| 1  | 4.99 | 100% | 100% | 1.0× |
| 8  | 0.66 | 95%  | 63%  | 5.9× |
| 16 | 0.43 | 73%  | 51%  | 9.4× |
| 64 | 0.24 | 33%  | 30%  | 20.0× |

The iteration count stays at 19–20 for every number of processes, so the differences come from the
hardware and communication, not from the algorithm.

**Why:**
- **The solve is near ideal up to 8 processes, then memory-bandwidth-bound.** A CG iteration is mostly
  sparse matrix-vector products and vector updates, which do very few flops per byte loaded, so the
  speed is set by memory bandwidth. All cores of a socket share its memory channels: up to about
  8 processes each core still gets enough bandwidth, beyond that the channels are saturated and extra
  cores mostly wait for data. Communication is not yet the limit: at 64 processes each process still
  owns about 65,000 unknowns.
- **Setup loses efficiency already at 2 processes.** GAMG setup (graph aggregation, building the coarse
  operators $P^T A P$) is irregular, index-heavy work with several communication rounds. On the coarse
  levels there are few unknowns but still all processes, so latency and load imbalance dominate.
  On 1 process none of this parallel overhead exists, so the first step pays a fixed cost (68%),
  after which the efficiency declines slowly.
- The solve is slightly superlinear at 2–4 processes (101–103%). Each process owns only $1/p$ of the
  matrix, but even at 2 processes that is about 125 MB, far more than one 32 MB L3 slice, so the
  likely cause is more total cache and bandwidth; the effect is small and close to run-to-run noise.

### Weak scaling (fixed work per process: about 263,000 unknowns)

$M$ doubles and the number of processes grows 4×; ideal is constant time, $E(p) = T(1)/T(p) = 100\%$.

![Weak scaling efficiency](results/weak_efficiency.png)

| Processes | $M$ | Iterations | Solve time (s) | Time per iteration (s) | Solve efficiency | Per-iteration efficiency |
|---|---|---|---|---|---|---|
| 1  | 513  | 15 | 0.21 | 0.014 | 100% | 100% |
| 4  | 1025 | 18 | 0.27 | 0.015 | 78%  | 94%  |
| 16 | 2049 | 20 | 0.43 | 0.022 | 49%  | 66%  |
| 64 | 4097 | 22 | 1.60 | 0.073 | 13%  | 19%  |

**Why:**
- **GAMG is nearly $h$-independent.** From $M = 513$ to $4097$ ($h$ 8× smaller) the iterations grow
  only from 15 to 22 (1.5×), whereas CG with a simple preconditioner would need about 8× more
  ($\propto 1/h$). More iterations explain only a small part of the efficiency loss.
- **Each iteration gets slower although every process does the same work.** The time per iteration
  grows from 0.014 s to 0.073 s (about 5×). Each process loads the same amount of data per iteration,
  but the memory bandwidth is shared: 1 process has a whole socket's bandwidth, at 64 processes
  32 cores share each socket's channels.
- **The big jump is from 16 to 64 processes.** Below the saturation point extra processes are almost
  free (1 → 4: time per iteration 0.014 → 0.015 s); once the memory channels are saturated, doubling the
  cores halves the bandwidth per core. This matches strong scaling, where the solve efficiency stays
  near 100% up to 8 processes and then drops quickly.

**Summary:** both studies show that on one node this memory-bound solver is limited by shared memory
bandwidth from about 8–16 processes on, and that GAMG keeps the iteration count nearly constant, which
is the precondition for good weak scaling. Next steps: bind processes to cores, and scale across
several nodes, where each node adds its own memory bandwidth.
