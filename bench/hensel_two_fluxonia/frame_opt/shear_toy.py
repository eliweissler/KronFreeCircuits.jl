"""Toy model for the shear rule (shear_rule.md): one junction coordinate x plus one harmonic frame mode f,

    H = 4 EC n_x^2 + 1/2 EL x^2 - EJ cos(x + theta) + 4 ECf n_f^2 + 1/2 ELf f^2 + g x f .

Frame x_f = y + a x with a = -s g / ELf (s = shear fraction, 1 = full shear):

    H = [4 EC n^2 + 1/2 EL'(s) x^2 - EJ cos(x + theta)] + [4 ECf'(s) n_y^2 + 1/2 ELf y^2]
        + (1 - s) g x y + 8 EC s (g / ELf) n n_y,
    EL'(s) = EL - (2 s - s^2) g^2 / ELf,   ECf'(s) = ECf + a^2 EC.

"Tree": keep the lowest kJ eigenstates of the junction bracket and the lowest kf Fock levels of the frame bracket, solve
the root in their product. Scored on the transitions among the lowest NLEV levels against a converged solve.

    python3 shear_toy.py            # all tables of shear_rule.md, section "Toy model"
"""
import numpy as np

NLEV = 6


def junction(EC, EL, EJ, theta, N=401, L=5 * np.pi, K=90):
    """Lowest K eigenpairs of 4 EC n^2 + EL x^2/2 - EJ cos(x+theta) (sinc DVR); returns E, x, n in the eigenbasis."""
    x = np.linspace(-L, L, N)
    dx = x[1] - x[0]
    i = np.arange(N)
    d = i[:, None] - i[None, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        T = np.where(d == 0, np.pi**2 / 3, 2.0 * (-1.0) ** d / d**2) / dx**2
        D = np.where(d == 0, 0.0, (-1.0) ** d / d) / dx
    H = 4 * EC * T + np.diag(0.5 * EL * x**2 - EJ * np.cos(x + theta))
    E, V = np.linalg.eigh(H)
    V = V[:, :K]
    return E[:K], V.T @ (x[:, None] * V), -1j * (V.T @ D @ V)


def fock(n, EC, EL):
    sig = (2 * EC / EL) ** 0.25                      # y = sig (b + b^dag), n_y = i (b^dag - b) / (2 sig)
    b = np.diag(np.sqrt(np.arange(1, n)), 1)
    return np.sqrt(8 * EC * EL) * (np.arange(n) + 0.5), sig * (b + b.T), 1j * (b.T - b) / (2 * sig), sig


def frame(p, s):
    a = -s * p["g"] / p["ELf"]
    return dict(a=a, ELx=p["EL"] - (2 * s - s * s) * p["g"] ** 2 / p["ELf"], ECf=p["ECf"] + a * a * p["EC"],
                G=(1 - s) * p["g"], Gn=-8 * p["EC"] * a)


def levels(p, s, kJ, kf, nlev=NLEV, jun=None):
    fr = frame(p, s)
    EJ_, X, Nn = jun if jun is not None else junction(p["EC"], fr["ELx"], p["EJ"], p["theta"])
    Ef, Y, Ny, _ = fock(kf, fr["ECf"], p["ELf"])
    X, Nn, EJ_ = X[:kJ, :kJ], Nn[:kJ, :kJ], EJ_[:kJ]
    H = np.kron(np.diag(EJ_), np.eye(kf)) + np.kron(np.eye(kJ), np.diag(Ef)) + fr["G"] * np.kron(X, Y) \
        + fr["Gn"] * np.kron(Nn, Ny)
    return np.linalg.eigvalsh(H)[:nlev]


def worst(E, Eref):
    t = lambda e: e[None, :] - e[:, None]
    return np.max(np.abs(t(E) - t(Eref)))


def moments(p, s, jun=None):
    """Sum-rule quantities of the junction leaf's ground state in frame s: X = <dx^2> (connected), N2 = <n^2>,
    w1 = 4 EC / X (f-sum mean frequency), w2 = 8 EC sqrt(N2 / X); Om = frame frequency in that frame."""
    fr = frame(p, s)
    E, X, Nn = jun if jun is not None else junction(p["EC"], fr["ELx"], p["EJ"], p["theta"])
    X2 = np.real((X @ X)[0, 0]) - np.real(X[0, 0]) ** 2
    N2 = np.real((Nn @ Nn)[0, 0])
    Om = np.sqrt(8 * fr["ECf"] * p["ELf"])
    return dict(X=X2, N2=N2, w1=4 * p["EC"] / X2, w2=8 * p["EC"] * np.sqrt(N2 / X2), Om=Om, E=E, x=X, n=Nn)


def rule(p):
    """s* = (1 + r1) / (1 + 2 r1 + r2^2), r1 = w1/Om, r2 = w2/Om, iterated to self-consistency in the frame s*."""
    s = 1.0
    for _ in range(30):
        m = moments(p, s)
        r1, r2 = m["w1"] / m["Om"], m["w2"] / m["Om"]
        s = (1 + r1) / (1 + 2 * r1 + r2 * r2)
    return s, m


def well_frequency(p, s):
    """sqrt(8 EC V''(x0)) at the minimum of the junction leaf's potential in frame s."""
    fr = frame(p, s)
    x = np.linspace(-4 * np.pi, 4 * np.pi, 100001)
    x0 = x[np.argmin(0.5 * fr["ELx"] * x**2 - p["EJ"] * np.cos(x + p["theta"]))]
    return np.sqrt(8 * p["EC"] * (fr["ELx"] + p["EJ"] * np.cos(x0 + p["theta"])))


def identity_check(p, s=0.6):
    """<m| i 8 EC n |k> = -(E_m - E_k) x_mk and the f-sum rule sum_m w_mk |x_mk|^2 = 4 EC, on the DVR eigenstates."""
    fr = frame(p, s)
    E, X, Nn = junction(p["EC"], fr["ELx"], p["EJ"], p["theta"])
    lhs = 1j * 8 * p["EC"] * Nn[:40, :40]
    rhs = -(E[:40, None] - E[None, :40]) * X[:40, :40]
    fsum = np.sum((E[:, None] - E[None, :])[:, :4] * np.abs(X[:, :4]) ** 2, axis=0)
    return np.max(np.abs(lhs - rhs)), fsum / (4 * p["EC"])


JUNCTIONS = {
    # the coupler rf-SQUID at Phi_c = 0.3 and a fluxonium at half flux, local-coordinate values of circuit.jl
    "coupler": dict(EC=0.7748, EL=12.113, EJ=3.5, theta=2 * np.pi * 0.3),
    "fluxonium": dict(EC=0.5534, EL=1.6346, EJ=8.98, theta=np.pi),
}
ECF = 0.3874
KAPPA = 0.25                                      # g = KAPPA sqrt(EL ELf): f1-c is 0.26, f3-q 0.19 in the circuit
TRUNC = [(40, 1), (40, 2), (40, 3), (6, 3), (10, 4), (4, 20), (8, 20)]   # frame cut | both | junction cut
SGRID = np.round(np.linspace(-0.2, 1.4, 161), 2)

if __name__ == "__main__":
    np.set_printoptions(linewidth=200, precision=4, suppress=True)
    for name, J in JUNCTIONS.items():
        print(f"\n=== junction: {name} {J}, ECf = {ECF}, g = {KAPPA} sqrt(EL ELf)")
        p0 = dict(J, ECf=ECF, ELf=20.0, g=KAPPA * np.sqrt(J["EL"] * 20.0))
        err, fs = identity_check(p0)
        print(f"identity <m|i 8EC n|k> = -(E_m-E_k) x_mk: max deviation {err:.1e} GHz; f-sum / 4EC for k=0..3: {fs}")
        print("   ELf   Om(s*)   w1     w2   w_well | rule s*  Om/(Om+w_well) | best s (kJ,kf): "
              + " ".join(f"{str(t):>7s}" for t in TRUNC)
              + " | error (MHz) at s = 0, 1, rule, best: (40,3)                | (10,4)")
        for ELf in [0.5, 1, 2, 3.27, 5, 7.56, 12, 20, 40, 68.4, 150]:
            p = dict(J, ECf=ECF, ELf=ELf, g=KAPPA * np.sqrt(J["EL"] * ELf))
            Eref = levels(p, 1.0, 70, 40)
            assert worst(Eref, levels(p, 0.0, 70, 40)) < 1e-6      # the spectrum does not depend on the frame
            sstar, m = rule(p)
            ww = well_frequency(p, sstar)
            errs = np.zeros((len(SGRID), len(TRUNC)))
            for i, s in enumerate(SGRID):
                fr = frame(p, s)
                jun = junction(p["EC"], fr["ELx"], p["EJ"], p["theta"], K=40)
                errs[i] = [worst(levels(p, s, kJ, kf, jun=jun), Eref) for kJ, kf in TRUNC]
            best = SGRID[np.argmin(errs, axis=0)]
            at = lambda s, t: 1e3 * errs[int(np.argmin(np.abs(SGRID - s))), t]
            cols = " | ".join(" ".join(f"{at(s, t):9.3g}" for s in (0.0, 1.0, sstar, best[t])) for t in (2, 4))
            print(f"{ELf:6.2f} {m['Om']:7.3f} {m['w1']:6.3f} {m['w2']:6.3f} {ww:6.3f} |  {sstar:5.3f}      {m['Om']/(m['Om']+ww):5.3f}      |                 "
                  + " ".join(f"{b:7.2f}" for b in best) + " | " + cols, flush=True)
