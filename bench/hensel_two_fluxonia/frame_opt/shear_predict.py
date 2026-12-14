"""The shear rule of shear_rule.md applied to the Hensel circuit: per (frame mode, junction) pair the predicted shear
fraction, the zero-point couplings, and the harmonic-block estimate for shearing f1 onto q1.
Reads shear_matrices.json (written by shear_dump.jl: local-coordinate E_C diagonal and E_L of circuit.jl).

    python3 shear_predict.py
"""
import json, os
import numpy as np
from shear_toy import junction

HERE = os.path.dirname(os.path.abspath(__file__))
d = json.load(open(os.path.join(HERE, "shear_matrices.json")))
EC, EL, names = np.array(d["EC"]), np.array(d["EL"]), d["names"]
J, F = [0, 1, 2], [3, 4, 5]
EJ = {"q1": 8.98, "q2": 8.98, "c": 3.5}
FLUXES = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]
ASTAR = -np.linalg.solve(EL[np.ix_(F, F)], EL[np.ix_(F, J)])
sig = lambda ec, el: (2 * ec / el) ** 0.25


def leaf_moments(j, ELjj, fc):
    """Connected moments of junction leaf j (diagonal inductive energy ELjj) in its ground state."""
    theta = np.pi if names[j] != "c" else 2 * np.pi * fc
    E, X, N = junction(EC[j], ELjj, EJ[names[j]], theta, K=60)
    x2 = np.real((X @ X)[0, 0]) - np.real(X[0, 0]) ** 2
    n2 = np.real((N @ N)[0, 0])
    return x2, n2, E[1] - E[0]


def linearized(j, ELjj, fc):
    """Well frequency and (for a symmetric double well) the well position from the classical potential alone."""
    theta = np.pi if names[j] != "c" else 2 * np.pi * fc
    x = np.linspace(-4 * np.pi, 4 * np.pi, 200001)
    V = 0.5 * ELjj * x**2 - EJ[names[j]] * np.cos(x + theta)
    x0 = x[np.argmin(V)]
    curv = ELjj + EJ[names[j]] * np.cos(x0 + theta)
    wp = np.sqrt(8 * EC[j] * curv)
    double = names[j] != "c"                       # the fluxonia at half flux: two wells at +-x0
    if double:
        X = x0**2 + 4 * EC[j] / wp
        return 4 * EC[j] / X, np.sqrt(4 * EC[j] / X * wp), wp, x0
    return wp, wp, wp, x0


def sstar(w1, w2, f, j):
    """Self-consistent s* = (1 + r1) / (1 + 2 r1 + r2^2) with Om(s) = sqrt(8 (ECf + s^2 a*^2 ECJ) ELff)."""
    s = 1.0
    for _ in range(50):
        Om = np.sqrt(8 * (EC[f] + (s * ASTAR[f - 3, j]) ** 2 * EC[j]) * EL[f, f])
        r1, r2 = w1 / Om, w2 / Om
        s = (1 + r1) / (1 + 2 * r1 + r2 * r2)
    return s, Om


def rms_coupling(g, s, a, f, j, x2, n2):
    """sqrt of || P_(one f quantum) H_c |k, 0_f> ||^2 = g sig_f sqrt((1-s)^2 X - 2 s (1-s) c + s^2 P), GHz."""
    ecf = EC[f] + (s * a) ** 2 * EC[j]
    Om = np.sqrt(8 * ecf * EL[f, f])
    c, P = 4 * EC[j] / Om, (8 * EC[j] / Om) ** 2 * n2
    return abs(g) * sig(ecf, EL[f, f]) * np.sqrt(max((1 - s) ** 2 * x2 - 2 * s * (1 - s) * c + s * s * P, 0.0))


print("full shear a* (rows f1 f2 f3; columns q1 q2 c):\n", np.round(ASTAR, 4))
ELs = EL.copy()                                    # Schur complement on the junctions (full shear of all three)
ELs[np.ix_(J, J)] = EL[np.ix_(J, J)] - EL[np.ix_(J, F)] @ np.linalg.solve(EL[np.ix_(F, F)], EL[np.ix_(F, J)])

print("\n(frame, junction): g = E_L[f,J]; Om_f unsheared; junction leaf (Schur E_L) w1 = 4EC/<dx^2>, w2 = 8EC sqrt(<n^2>/<dx^2>),")
print("the same from the classical potential alone (lin), the leaf's 0-1 transition; rule s* (leaf moments | linearized | harmonic Om/(Om+w_well))")
for f, j in [(5, 0), (4, 0), (3, 2)]:
    g = EL[f, j]
    for fc in (FLUXES if names[j] == "c" else [0.5]):
        x2, n2, w01 = leaf_moments(j, ELs[j, j], fc)
        w1, w2 = 4 * EC[j] / x2, 8 * EC[j] * np.sqrt(n2 / x2)
        l1, l2, wp, x0 = linearized(j, ELs[j, j], fc)
        s, Om = sstar(w1, w2, f, j)
        sl, _ = sstar(l1, l2, f, j)
        sh, _ = sstar(wp, wp, f, j)
        Om0 = np.sqrt(8 * EC[f] * EL[f, f])
        cps = [rms_coupling(g, t, ASTAR[f - 3, j], f, j, x2, n2) for t in (0.0, 1.0, s)]
        lab = f"{names[f]}-{names[j]}" + (f" Phi_c={fc:.1f}" if names[j] == "c" else "")
        print(f"{lab:16s} g={g:7.4f} Om_f={Om0:6.3f} (at s*: {Om:6.3f}) | w1={w1:6.3f} w2={w2:6.3f} (lin {l1:6.3f} {l2:6.3f}; well {wp:6.3f}, x0 {x0:5.2f}) "
              f"w01={w01:6.3f} | s* = {s:5.3f} | {sl:5.3f} | {sh:5.3f} | rms coupling out of the f vacuum (GHz): s=0 {cps[0]:6.4f}, s=1 {cps[1]:6.4f}, s* {cps[2]:6.4f}")

print("\nzero-point couplings of the harmonic diagonals (GHz): phi-phi g sig_J sig_f unsheared; charge 8 EC'[J,f] / (4 sig_J sig_f') fully sheared")
Sm = np.eye(6); Sm[np.ix_(F, J)] = ASTAR
Si = np.linalg.inv(Sm)
ECs, ELf = Si @ np.diag(EC) @ Si.T, Sm.T @ EL @ Sm
for f, j in [(5, 0), (4, 0), (3, 2)]:
    pp = abs(EL[f, j]) * sig(EC[j], EL[j, j]) * sig(EC[f], EL[f, f])
    nn = 8 * abs(ECs[j, f]) / (4 * sig(ECs[j, j], ELf[j, j]) * sig(ECs[f, f], ELf[f, f]))
    wj, Of = np.sqrt(8 * ECs[j, j] * ELf[j, j]), np.sqrt(8 * ECs[f, f] * ELf[f, f])
    print(f"{names[f]}-{names[j]}: phi-phi {pp:6.4f}, charge {nn:6.4f} (half of it, the archive README's convention: {nn/2:6.4f}); "
          f"ratio {nn/pp:5.3f}; harmonic w_J/Om_f' = {wj/Of:5.3f} (w_J {wj:5.2f}, Om_f' {Of:5.2f})")

# Shearing f1 onto q1 (no direct coupling): the pair (c, f1) as a harmonic block B coupled to q1 through
# x_q1 (x) [(g_c - |E_L[c,f1]| a) x_c + a E_L[f1,f1] y] - 8 EC_q a n_q1 (x) n_y; minimize || W(w) |0_B> ||^2 over a,
# W(w) = W0 + a W1, W0 = g_c x_c, W1 = E_L[c,f1] x_c + E_L[f1,f1] y - i w n_y  (w = q1 transition frequency).
print("\nharmonic-block estimate of the shear of f1 onto q1 (tree-aware optimum: 0.15-0.19)")
B = [2, 3]
for fc in (0.0, 0.3, 0.5):
    _, _, wp, x0 = linearized(2, EL[2, 2], fc)
    K = EL[np.ix_(B, B)].copy(); K[0, 0] = wp**2 / (8 * EC[2])        # coupler curvature incl. the junction
    Minv = np.diag(8 * EC[B])                                          # H = p^T Minv p / 2 + x^T K x / 2
    Mh = np.diag(1 / np.sqrt(8 * EC[B]))
    w2_, U = np.linalg.eigh(np.linalg.inv(Mh) @ K @ np.linalg.inv(Mh))
    w_ = np.sqrt(w2_)
    cov_x = np.linalg.inv(Mh) @ U @ np.diag(1 / (2 * w_)) @ U.T @ np.linalg.inv(Mh)   # <x x^T>
    cov_n = Mh @ U @ np.diag(w_ / 2) @ U.T @ Mh                                        # <n n^T>
    gc, gcf, Lff = EL[0, 2], EL[2, 3], EL[3, 3]
    out = []
    for w, wsq in ((0.0, 0.0), (0.317, 1.346**2), (5.7, 5.7**2)):
        num = gc * (gcf * cov_x[0, 0] + Lff * cov_x[0, 1])
        den = gcf**2 * cov_x[0, 0] + 2 * gcf * Lff * cov_x[0, 1] + Lff**2 * cov_x[1, 1] + wsq * cov_n[1, 1] + w * Lff
        out.append(-num / den)
    # post hoc: the a at which q1's coupling to the coupler-like (upper) normal mode of the block vanishes,
    # element = x_mk [(g_c + E_L[c,f1] a) v_c + a E_L[f1,f1] v_y + a w w_u v_y / (8 EC_f1)],  (v_c, v_y) = mode vector
    v = np.linalg.inv(Mh) @ U[:, 1]
    cancel = [-gc * v[0] / (gcf * v[0] + Lff * v[1] + w * w_[1] * v[1] / (8 * EC[3])) for w in (0.0, 5.7)]
    print(f"   coupler-like mode {w_[1]:.2f} GHz, (v_c, v_y) = ({v[0]/v[0]:.2f}, {v[1]/v[0]:.3f}): its coupling to q1 vanishes at a = "
          f"{cancel[0]:.2f} (w -> 0), {cancel[1]:.2f} (plasmon)")
    print(f"Phi_c={fc:.1f}: block modes {np.round(w_, 2)} GHz; a = {out[0]:.3f} (q1 transition w -> 0), {out[1]:.3f} "
          f"(sum-rule w1, w2 of the fluxonium), {out[2]:.3f} (plasmon 5.7 GHz); cancelling x_c x_q1 outright needs a = {-gc/gcf:.2f}")
