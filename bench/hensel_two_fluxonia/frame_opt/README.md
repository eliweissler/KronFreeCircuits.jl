# Spike: does optimizing the coordinate frame help the Hensel two-fluxonium tree? (2026-11-11/12)

Not part of the benchmark. Question (Eli): would a basis (frame) optimization, as done for the KITE
(`bench_archive/kite_meanfield/optimize.jl`), buy anything for the benchmark's binary tree?

Frames: x = S y in the local coordinates of `../circuit.jl`. "Junction-preserving" frames (`frame.jl`) keep every
junction coordinate and so every cosine single-mode: S = [I 0; A R], the frame modes shear onto the junctions (A) and
mix among themselves (R), 18 parameters; with `FRAME_NORMALIZE=1` R's columns are unit-norm (a frame column's scale
only rescales its Fock basis). The benchmark's shear of f2, f3 is one such frame. Every run: ewdesktop, CPU.

## Experiment 0: product energy (`run.jl`, logs `run.log`, `run_normalized.log`)

Minimize the mean-field product energy at Φ_c = 0.3 (LBFGS, forward differences). From the shear and from the unsheared
frame, with and without normalized columns, all four runs reach the same E_prod = 16.053708 GHz (exact E_0 16.041414;
the shear frame 16.094135, unsheared 16.107332) and the same A; R agrees to ~0.1 (a soft direction besides the scales).

The binary tree (k1 40/20, k2 60) in that frame, worst transition error among the lowest 8 levels over the six fluxes
against the converged reference (kHz), seconds per point (one pass, other jobs on the machine):

| frame | kM 30 | kM 60 | kM 120 | kM 240 |
|---|---|---|---|---|
| unsheared | 202 493, 0.65 s | 9 813, 0.85 s | 1 047, 1.85 s | 252, 5.0 s |
| shear f2, f3 (benchmark) | 10 167, 0.48 s | 5 981, 0.82 s | 174, 1.85 s | 3.9, 5.3 s |
| product-energy optimum | 169 077, 0.84 s | 7 547, 1.72 s | 4 788, 5.0 s | 128, 13.7 s |

The product energy rewards decoupling every pair of modes; the tree only cares about couplings across its cuts. At
the zero-point scale the coupling across the root cut M | P(q2, f2) is 0.63 GHz in the shear frame and 4.4 GHz at the
product optimum (inside M across the pairs: 0.45 against 2.4 GHz): the optimum mixes the frame modes, leaving
1.1-2.0 GHz couplings among them, and the tree puts them in different blocks.

## Experiment 1: tree-aware objective (`tree_objective.jl`, log `tree_objective.log`)

Minimize the sum of the lowest eight levels of a small all-Dense binary tree (k1 40/20, k2 30, kM 60) at Φ_c = 0.3,
normalized frames. The tree's levels are eigenvalues of H projected on its kept space, so the sum bounds the exact sum
from above (Ky Fan); lowering it means the kept space holds more of the low spectrum.

From the shear the sum falls from 148.768738 to 148.762810 GHz (5.9 MHz); from the unsheared frame (148.853468) it
reaches 148.762814: both starts end at the same value (150 iterations each, the cap; 87 and 47 min). The optimum adds an
asymmetric shear that follows the tree's partition (f1 takes 0.15-0.19 of q1, which shares M with it, and mixes 0.2 with
f2). Scored with the benchmark tree (k1 40/20, k2 60), alone on the machine:

| frame | kM 30 | kM 60 | kM 120 | kM 240 |
|---|---|---|---|---|
| shear f2, f3 (benchmark) | 10 167, 0.52 s | 5 981, 0.65 s | 174, 1.43 s | 3.9, 3.9 s |
| tree-optimized from shear | 9 639, 0.61 s | 4 015, 1.15 s | 167, 2.9 s | 3.5, 9.6 s |
| tree-optimized from unsheared | 9 406, 0.59 s | 4 124, 1.26 s | 170, 4.1 s | 3.7, 7.7 s |

The best frame for this tree lowers the error at a given kM by 4 to 35 %, not enough to drop a rung (1 MHz still needs
kM 120, 10 kHz kM 240), and every point costs 2 to 3 times more: the optimized frame has more nonzero couplings, so
every node's operator has more terms. The analytic shear is within a few MHz (in the eight-level sum) of the best
junction-preserving frame for this tree.

## Experiment 2: general frames with mean-field leaves (`general.jl`, `general_opt.jl`): on hold

General S (36 parameters, columns normalized; no mode is compact, so every invertible S is admissible), junction cosines
spread over several coordinates, Fock leaves, and leaves presented through the union of the mean-field solutions'
states (`augment`, the KITE recipe). Checked at the shear frame: the pieces reproduce the tree (133 kHz at kM 120,
Φ_c = 0.3, Fock leaves k1 24/16), and mean-field leaves give the same levels as bare ones (one mean-field solution, and
with single-mode cosines the mean field only displaces). A run started 2026-11-12 00:25 had not finished the first of its two LBFGS starts after 9 h (one objective evaluation with mean-field leaves was measured at 5-7 s near the shear frame; away from it the mean-field loop over 10 starts and the complex tree are evidently far slower, and the script printed no per-iteration progress); it was cancelled and the experiment set aside (Eli, 2026-11-12). To retry: log every iteration, cut the mean-field starts to the delocalized one plus four, and cap the iterations. A first full run segfaulted
in Julia's parallel GC marking (`run_normalized.log`); `--gcthreads=1` avoids that path.

## Reading

Within frames that keep the junction cosines single-mode, frame optimization does not buy anything worth having for this
tree: the product energy points the wrong way, and the tree-aware optimum improves accuracy by tens of percent at a 2-3×
cost per point. Most of the coupling across the root cut is the 0.45 GHz qubit-coupler term between two junction
coordinates, which no such frame can change; only general frames (experiment 2) could reach it.
