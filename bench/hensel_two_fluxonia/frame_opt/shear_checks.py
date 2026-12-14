"""SymPy checks of the algebra in shear_rule.md (sections 1 and 2).

    python3 shear_checks.py
"""
import sympy as sp

EC, EL, ECf, ELf, g, s = sp.symbols("E_C E_L E_Cf E_Lf g s", positive=True)
x, y, n, ny = sp.symbols("x y n n_y")            # classical: the quadratic forms transform like the operators

# 1. The frame x_f = y + a x, a = -s g / E_Lf: momenta n_x = n - a n_y, n_f = n_y.
a = -s * g / ELf
H = (4 * EC * n**2 + 4 * ECf * ny**2 + EL * x**2 / 2 + ELf * y**2 / 2 + g * x * y)
Hs = sp.expand(H.subs({n: n - a * ny, y: y + a * x}, simultaneous=True))
P = sp.Poly(Hs, x, y, n, ny)
assert sp.simplify(P.coeff_monomial(x * y) - (1 - s) * g) == 0                       # phi-phi coupling
assert sp.simplify(P.coeff_monomial(n * ny) - 8 * EC * s * g / ELf) == 0             # charge coupling
assert sp.simplify(P.coeff_monomial(x**2) - (EL - (2 * s - s**2) * g**2 / ELf) / 2) == 0
assert sp.simplify(P.coeff_monomial(ny**2) - 4 * (ECf + a**2 * EC)) == 0
assert P.coeff_monomial(y**2) == ELf / 2 and P.coeff_monomial(n**2) == 4 * EC
print("1. sheared Hamiltonian: couplings (1-s) g x y + 8 E_C s (g/E_Lf) n n_y, E_L' and E_Cf' as stated: OK")

# 2. Harmonic junction: coefficient of the pair-creation term a^dag b^dag, with x = sx (a + a^dag),
#    n = i (a^dag - a) / (2 sx), 4 E_C = w sx^2, 2 E_Lf sy^2 = Om.
w, Om, sx, sy = sp.symbols("omega Omega sigma_x sigma_y", positive=True)
A, Ad, B, Bd = sp.symbols("a a^dag b b^dag")     # only terms linear in each mode appear: commutative symbols suffice
Hc = (1 - s) * g * sx * (A + Ad) * sy * (B + Bd) + 8 * EC * s * g / ELf * (sp.I * (Ad - A) / (2 * sx)) * (sp.I * (Bd - B) / (2 * sy))
Hc = sp.expand(Hc.subs({EC: w * sx**2 / 4, ELf: Om / (2 * sy**2)}))
pair = sp.simplify(Hc.coeff(Ad, 1).coeff(Bd, 1) / (g * sx * sy))
swap = sp.simplify(Hc.coeff(Ad, 1).coeff(B, 1) / (g * sx * sy))
assert sp.simplify(pair - ((1 - s) - s * w / Om)) == 0 and sp.simplify(swap - ((1 - s) + s * w / Om)) == 0
assert sp.simplify(pair.subs(s, Om / (Om + w))) == 0
print("2. harmonic junction: a^dag b^dag coefficient g sx sy [(1-s) - s w/Om], zero at s = Om/(Om+w);"
      " a^dag b coefficient g sx sy [(1-s) + s w/Om] =", sp.simplify(swap.subs(s, Om / (Om + w))), "times g sx sy there: OK")

# 3. The minimizer of (1-s)^2 X - 2 s (1-s) c + s^2 P, and its harmonic limit.
X, c, Pn = sp.symbols("X c P", positive=True)
f = (1 - s) ** 2 * X - 2 * s * (1 - s) * c + s**2 * Pn
sopt = sp.solve(sp.diff(f, s), s)[0]
assert sp.simplify(sopt - (X + c) / (X + 2 * c + Pn)) == 0
assert sp.simplify(f.subs(s, sopt) - (X * Pn - c**2) / (X + 2 * c + Pn)) == 0
r = sp.symbols("r", positive=True)
assert sp.simplify(sopt.subs({c: r * X, Pn: r**2 * X}) - 1 / (1 + r)) == 0
print("3. s* = (X + c)/(X + 2c + P), residual (X P - c^2)/(X + 2c + P); harmonic (c = r X, P = r^2 X): s* = 1/(1+r), residual 0: OK")
