# No symmetry of order 7 for 43 equiangular lines in C^7

An *endpoint ETF* in C^d is an equiangular tight frame of N = d² − d + 1 vectors. For d = 7 there are
43 vectors with |⟨x,y⟩|² = 6/49 (unit vectors); there is no projective plane of order 6, and
**whether such an ETF exists is open**. This note excludes symmetries of order 7.

**Theorem.** Let X be an ETF of 43 vectors in C^7, and let Aut(X) be the group of unitary and antiunitary
maps of C^7, modulo scalars, that permute X. Then Aut(X) has no element of order 7. Hence
|Aut(X)| ∈ {1, 2, 3, 6}, and Aut(X) is cyclic.

This improves |Aut(X)| ∈ {1, 2, 3, 6, 7} (Proposition `prop:43aut` of `paper/transitive.pdf` in
[equiangular-tight-frames-projective-planes](https://github.com/yudaikobayashi/equiangular-tight-frames-projective-planes)).
The proof uses a computer: an interval branch and bound in single precision on a GPU, with explicit
rounding-error bounds, about 1.1 × 10^13 boxes.

> Most derivations and programs were made by AI (Claude, Anthropic) under the author's direction. **Not peer reviewed.**

## 1. Reduction to 15 equations in 12 angles

Earlier results used (all in the repositories cited, not peer reviewed):

- (F) X is flat with respect to an orthonormal basis (u_k), and this basis is unique up to phases and order
  ([maximal-complex-etf-flat](https://github.com/yudaikobayashi/maximal-complex-etf-flat), formalised in Lean 4;
  uniqueness: Lemma `lem:basic`(a) of `transitive.pdf`). We scale the vectors so that |x_k| = 1; then
  ⟨x,x⟩ = 7 and |⟨x,y⟩|² = 6 for distinct x, y ∈ X.
- (P) `transitive.pdf`, Lemma `lem:fix` and Proposition `prop:43`: an element g of prime order p of the unitary
  subgroup G_0 is a monomial matrix U = P_σ Δ; the subgroup K_0 fixing every line C u_k is trivial
  (an element of K_0 of prime order p would have no fixed point in X, so p | 43, and p = 43 is excluded by
  the Bruck–Ryser theorem); g fixes f = t² − t + 1 elements of X, where t is the number of fixed points of σ.
  Moreover |Aut(X)| divides 42 (this part also uses Theorem 8 of
  [quaternionic-simplices-fano-planes](https://github.com/yudaikobayashi/quaternionic-simplices-fano-planes)),
  and an antiunitary involution centralises G_0 (Proposition `prop:43aut`(a)).

Now let g ∈ Aut(X) have order 7. It is unitary (g = (g²)⁴). As K_0 = 1, σ is a 7-cycle, so t = 0 and g fixes
exactly one element x_0 of X; every nontrivial power of g also has order 7, so the other 42 elements form
six regular orbits of length 7. Index the basis by Z_7 so that σ(k) = k + 1. A diagonal gauge
u_k ↦ λ_k u_k makes Δ scalar, so g = P, the cyclic shift (P v)_{k+1} = v_k. Then P x_0 = ζ x_0 with ζ⁷ = 1,
and the gauge diag(ζ^k) turns x_0 into the all-ones vector **1** (and P into ζP, the same element of Aut(X)).

Take y and z in two different orbits and scale them so that y_0 = z_0 = 1:
y = (1, e^{iθ_1}, …, e^{iθ_6}), z = (1, e^{iφ_1}, …, e^{iφ_6}). The 15 vectors **1**, P^m y, P^m z (m ∈ Z_7) are
in X, so |⟨u,v⟩|² = 6 for any two of them. Using |⟨P^a u, P^b v⟩| = |⟨u, P^{b−a} v⟩| the distinct conditions are

- |Σ_k y_k|² = 6, |Σ_k z_k|² = 6,
- |⟨y, P^m y⟩|² = 6 and |⟨z, P^m z⟩|² = 6 for m = 1, 2, 3,
- |⟨y, P^m z⟩|² = 6 for m = 0, …, 6:

**15 equations in 12 real angles.** Each has the form |h(θ,φ)|² = 6 with h a sum of 7 terms e^{iψ}, where ψ is
0, ±θ_a, ±φ_a or a difference of two angles. The file `code/z7pair.eq` lists them
(written by `code/make-equations.py z7pair`); `code/check-equations.py` checks them against inner products
computed from the 15 vectors.

The computation below shows that the system has **no real solution** in [0, 2π]^12. So there is no element of
order 7; with |Aut(X)| | 42 this leaves |Aut(X)| ∈ {1, 2, 3, 6}, and if |Aut(X)| is even the involution
centralises G_0, so Aut(X) is cyclic. No case distinction is involved: the argument needs only two of the six
orbits, for any ETF with a symmetry of order 7.

## 2. Method

**Boxes.** An angle is stored as an integer u mod 2^32, θ = 2π u / 2^32. A box is a centre u_j and a level k_j for
each of the 12 angles, with half-width 2^{−k_j} turns (2π · 2^{−k_j} rad). Bisection of the widest side (lowest
index on ties) replaces u_j by u_j ± 2^{31−k_j} and k_j by k_j + 1: exact integer arithmetic, so the children
cover the parent exactly and reduction mod 2π is exact. The root box is [0, 2π]^12. A box that is not excluded
when all half-widths are below 10^{−6} (k ≥ 23) is reported as "left"; none was.

**Exclusion test** (for each equation h = Σ_t e^{iφ_t}, box with centre c and half-widths r_j; φ_t = Σ_j c_{tj} θ_j,
w_t = Σ_j |c_{tj}| r_j, g_j = ∂h/∂θ_j(c), ψ_t = φ_t(θ) − φ_t(c), |ψ_t| ≤ w_t). The box is excluded if √6 lies
outside the enclosure of |h| obtained from any of:

1. first order: | |h(θ)| − |h(c)| | ≤ Σ_t w_t;
2. centred form: h(θ) = h(c) + Σ_j g_j (θ_j − c_j) + R, |R| ≤ Σ_t w_t²/2 (from |e^{iψ} − 1 − iψ| ≤ ψ²/2),
   projected on v = conj(h(c))/|h(c)|: |h(θ)| ≥ Re(v h(θ)) and |h(θ)| ≤ |v h(θ)|;
3. second order: e^{iψ} = 1 + iψ − ψ²/2 + ρ, |ρ| ≤ |ψ|³/6. With p_t + i q_t = v e^{iφ_t(c)} and 0 ≤ ψ_t² ≤ w_t²,
   Re(v h(θ)) ∈ [a − s_r − Q_lo − R_3, a + s_r + Q_hi + R_3], |Im(v h(θ))| ≤ s_i + max(Q_p, Q_m) + R_3,
   where a = |h(c)|, s_r = Σ_j |Re(v g_j)| r_j, s_i = Σ_j |Im(v g_j)| r_j, Q_lo = Σ_t max(0, p_t) w_t²/2,
   Q_hi = Σ_t max(0, −p_t) w_t²/2, Q_p, Q_m likewise with ±q_t, R_3 = Σ_t w_t³/6.

**Rounding errors** (single precision on the GPU, `code/gpu/eval.comp`; u = 2^{−23} = 1 ulp at 1, so u bounds
the relative error of one correctly rounded operation in any rounding mode, round-to-nearest or towards zero).
The Vulkan specification requires correctly rounded addition, subtraction, multiplication and integer-to-float
conversion, division within 2.5 ulp and inversesqrt within 2 ulp (sqrt is inherited from 1/inversesqrt).
All arithmetic is declared `precise`; in the compiled SPIR-V every floating-point addition, subtraction,
multiplication and division carries `NoContraction`, except the final `lower − margin` and `upper + margin`,
whose operand `margin` is itself a decorated product, so no contraction is possible there either; SPIR-V
without fast-math flags allows no reassociation. No built-in sin or cos is used; no subnormal numbers occur
(the smallest quantities are about w³ ≈ 10^{−19}). The shader binary used in the run is byte-identical to the
one compiled from the published sources.

- (a) e^{iθ} at a centre: the nearest quadrant q is taken in integers, the remainder rem ∈ [−2^29, 2^29) is
  converted, x = rem · fl(2π)/2^32 (fl(2π)/2^32 is exact, and exceeds 2π/2^32 by a relative 2.8 × 10^{−8}),
  so |x − θ'| ≤ 1.8u for the true reduced angle θ', |θ'| ≤ π/4. Taylor polynomials of degree 10 (cos) and 11 (sin)
  are evaluated by Horner's rule (truncation < 1.2 × 10^{−10}); counting every fma as two roundings, the
  evaluation error is at most 14.8u (cos) and 10.6u (sin). The quadrant rotation is exact. In total
  |Ê − e^{iθ}| ≤ 21u; **the program uses D_1 = 40u**. (A NumPy emulation of the same float32 operations, with every fma as two roundings, on 8 million arguments
  including the quadrant boundaries, `code/gpu/sincos-emulation.py`: at most 1.16u. The work log reports at most
  1.10u for the GPU itself over 16.7 million arguments, `bbgpu.exe sincos`.)
- (b) A term with two factors: |ẑ − z| ≤ 2D_1 + D_1² + 2√2u(1 + D_1)² ≤ 85u = D_2.
- (c) h(c) and g_j are sums of such terms; `code/gpu/gen-shader-equations.py` computes for each equation
  bounds E_H ≥ |ĥ − h(c)| and E_G ≥ max_j |ĝ_j − g_j| from the term structure (inputs D_1, D_2, plus
  √2 n u · 1.01 Σ(1 + δ_t) for the summation), times 1.1, and writes them into the shader. For the 15 equations
  E_H ≈ 6.4 × 10^{−5} and E_G ≈ 2.4 × 10^{−5}.
- (d) These enter the tests through E_1 = E_H + E_G Σ_j r_j (replacing h(c), g_j by ĥ, ĝ_j) and, in test 3,
  E_2 = E_1 + 1.1 D_2 Σ_t w_t²/2 (replacing e^{iφ_t(c)} by ẑ_t in the quadratic terms). The half-widths are
  r_j = fl(2π) · 2^{−k_j} ≥ 2π · 2^{−k_j}, computed exactly.
- (e) The evaluation of the bounds themselves (the modulus a, the direction v, sums of at most 12 terms, one square
  root) moves each bound by at most about 45u · Mag, with Mag = a + s_r + s_i + (remainders) + 3.
  **The program uses 64u · Mag**: a box is excluded only if lower bound − 64u·Mag > fl(√6) or
  upper bound + 64u·Mag < fl(√6); the rounding of fl(√6) is inside 64u · 3. The effective margin is about 10^{−4}.
- A NaN would make both comparisons false, i.e. the box would not be excluded.

The same tests in double precision with margin 10^{−9} (`exclude_cpu2` in `code/gpu/bbgpu.cpp`) serve as the CPU
reference in the agreement checks below.

**Symmetry.** The system is invariant under a group of order 24: complex conjugation (θ, φ) ↦ (−θ, −φ); the
multipliers x_k ↦ x_{ak}, a ∈ Z_7^× (which fix x_0 and the coordinate 0, and conjugate P to a power of P);
and the exchange y ↔ z. These maps permute the angles and possibly change their signs, so they map the
grid of 4^12 = 2^24 boxes ("jobs": each angle split into the quarters [qπ/2, (q+1)π/2]) to itself.
If a real solution s lay in a job box B, then g(s) would be a solution in the job box g(B) for each of the 24 maps g,
and one of the g(B) is the representative of the orbit of B; so it suffices to exclude one job per orbit: `code/gpu/symmetry-reps.py` gives 700,104 orbits (2^24/23.96).

**Implementation** (`code/gpu/`): Vulkan compute shaders (`eval.comp`, `ctl.comp`, `copy.comp`) and a host
program (`bbgpu.cpp`). Boxes are kept on a GPU stack; each step takes up to 2^18 boxes, evaluates them and pushes
the children of the boxes that are not excluded. Overflow of the stack, a capped job, or an interrupted batch is
never written as a finished job.

## 3. Result

`results/z7pair-l24.out.xz` (one line per job: `job J L 24 boxes N left M`):
700,104 of 700,104 jobs, 1.1122 × 10^13 boxes, **0 boxes left**, 0 capped jobs
(`results/summary.txt`). The run took about 3.6 GPU-hours on an NVIDIA GeForce RTX 4070 Ti SUPER
(8 hours of wall time, shared with other computations), on 2026-12-24.
The number of boxes per job ranges from 1 to 5.2 × 10^8 (median 7.8 × 10^6).

## 4. Controls and independent checks

- **Positive controls** (systems with solutions, same programs): for d = 3, the Fano plane gives solutions of
  the analogous systems. Z_3 with x_0 and two orbits (`code/ctrl3.eq`, 4 angles) and Z_3 × ⟨κ⟩ with one orbit
  (`code/z6d3.eq`, 2 angles): the boxes that are not excluded all lie near points of (2π/7)Z^n, the known
  solutions (`results/controls.txt`).
- **Negative controls**: the systems for Z_7 ⋊ Z_3 and Z_7 × ⟨κ⟩ (`code/g21.eq`, `code/z14.eq`, 6 angles), which
  an independent CPU interval program with directed rounding had already excluded, are excluded by the GPU
  program as well.
- **Agreement of the exclusion decisions**: about 15 million boxes, enumerated on the CPU, were classified by the
  GPU and by the double-precision reference (`results/classify-order1.txt`, `results/classify-order2.txt`),
  for z7pair (6 jobs), the two negative and the two positive controls. No box was excluded by the GPU and kept
  by the CPU; the differences are boxes that the CPU excludes and the GPU, with its larger margin,
  keeps (at most 0.13% of the boxes for the systems without solutions; more near the solutions of the
  positive controls, where the margin 10^{−4} matters). Whole runs of the GPU program and of the CPU reference
  give numbers of boxes within 0.12% of each other (z14; z7pair job 3842282).
- **Independent rigorous recomputation on the CPU**: `code/cpu/interval-bb.c` is a separate program
  (double precision with the rounding mode set to +∞ and lower bounds computed as −((−x) ∘ y); the values
  e^{iφ(c)} at the centres are enclosed using tables of exp(2πi a/2^15) and exp(2πi b/2^30) written and checked
  with 200-bit mpmath by `code/cpu/make-table.py`; tests 1 and 2 only). It numbers the jobs in the same way.
  It recomputed 232 jobs of the production run, chosen at random among the jobs of small cost
  (100 with at most 10^4 GPU boxes, 132 with 10^4 to 8.4 × 10^5; 1.5 × 10^7 GPU boxes and 3.8 × 10^7 CPU boxes
  in all; `code/cpu/spot-check.py`, `results/cpu-spot-check.txt`): **all excluded, none left**.
  (The driver also lists larger strata; they were not reached, as the machine was fully loaded and the check
  ran at idle priority. The sample therefore says nothing about the expensive jobs specifically.)
  Earlier, the same program excluded the whole of the 6-angle systems for Z_7 ⋊ Z_3 and Z_7 × ⟨κ⟩ (`g21.eq`, `z14.eq`).
- **Equations and symmetry**: `code/check-equations.py` (output `results/check-equations.txt`) checks that
  (1) the 15 equations are exactly the distinct off-diagonal |⟨u,v⟩|² of the 15 vectors, at random angles;
  (2) the 24 maps preserve the system; (3) the numbering of jobs is that of the host program;
  (4) recomputing the orbits of the 24 maps on the 2^24 jobs by a different method, mapping points of each box,
  gives the same 700,104 representatives and orbit sizes, and every representative is a finished job with
  0 boxes left.

**What the rigour rests on.** The exclusion inequalities are elementary. The GPU part relies on the
floating-point guarantees of the Vulkan specification and on the driver honouring them (correct rounding of
+, −, ×, conversions; no contraction of `precise` operations). A violation would be visible only through the
controls and the CPU recomputation of a sample, not excluded by them. The error bounds have a margin of about
2 over the analysis (40u used against 21u; 64u against about 45u).

## 5. Reproduction

Requirements: Windows, a Vulkan 1.3 GPU with subgroup operations, the Vulkan SDK (`glslc`), MinGW-w64 `g++`,
Python 3 with NumPy (and mpmath for the CPU table).

```
cd code/gpu
./build.sh                                   # bbgpu.exe
./build-shaders.sh z7pair2 ../z7pair.eq --order2
DUTY=1.0 ./run-production.sh                 # writes z7pair-reps.txt, z7pair-l24.out; resumable
python summary.py                            # "ALL DONE, no box left ..."
./bbgpu.exe sincos 16777216 1                # measured error of e^{iθ}
./bbgpu.exe classify z7pair2 ../z7pair.eq 0 24 3842282 1000000   # CPU2=1 for the order-2 reference
```
CPU recomputation of one job (any job number J of the grid):
```
cd code/cpu
python make-table.py exp-table.bin
gcc -std=gnu11 -O2 -frounding-math -fno-math-errno -ffp-contract=off -o interval-bb.exe interval-bb.c -lm
./interval-bb.exe exp-table.bin ../z7pair.eq 24 J
```

The programs are those used for the run, with comments in Japanese. Changes for publication: file names, the
paths between them, and the GPU lock (a local convention), which is now taken only with `LOCK=1`, in the directory `gpu.lock`.

## Files

| Path | Content |
|---|---|
| `code/make-equations.py` | writes the equation files from the group elements |
| `code/z7pair.eq` | the 15 equations (format: `nv ne d−1`, then per equation the terms as lists of (angle, ±1)) |
| `code/ctrl3.eq`, `code/z6d3.eq`, `code/g21.eq`, `code/z14.eq` | controls |
| `code/check-equations.py` | checks (1)–(4) above |
| `code/gpu/` | GPU program, shader generator, symmetry representatives, production script, summary |
| `code/cpu/` | independent CPU interval program, table generator, spot-check driver |
| `results/` | job results of the production run, controls, agreement checks, CPU recomputation |

## License

Text and results: CC BY 4.0. Code: MIT (`code/LICENSE`). See `LICENSE`.
