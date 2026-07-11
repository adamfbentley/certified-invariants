"""Exploratory numerical checks for docs/SCORE_GEOMETRY.md / _II.md.

NOT a preregistered experiment (methodology #1 does not apply; nothing
here is citable as a result). Generated 2026-07-08 by a verification
subagent against a GENERIC stand-in spectral family:

    log S(k; a, nu, nu2, om) = nu - (1+2a) log k + log(1 + nu2 * k^-om)
    modes k_j = 2*pi*j/L, j = 1..L/2-1 (DC/Nyquist dropped)

This is NOT the legacy testbed's pinned convention — re-run against the
ported testbed in Stage 0 before relying on any constant.

Findings (2026-07-08 run, numpy 2.2.6):
  C1  FIM = Gram matrix of d(log S), convention constant 1 (complex
      modes); verified vs FD-Hessian of exact KL and MC score covariance.
  C2  Schur complement = squared projection residual (rel diff <=1e-12);
      I_aa=457.3, I_eff(nu,nu2)=61.8, I_eff(nu,nu2,om)=2.6 at the base
      point (a=0.35, om=0.5, L=256).
  C3  principal angle ~ om^1.01 as om->0; I_eff/I_aa ~ om^2; mechanism
      (k^-om ~ a + b log k) confirmed; window scaling only ~log L.
  C4  minimax linear-in-periodogram weights: convex program, closed form
      = SLSQP; risk interpolates 1/I_eff(nu-only) at U=0 ->
      1/I_eff(nu,nu2) at U->inf. NOTE: efficient-score weights are the
      U->INF limit (the U->0 claim in early drafting was reversed).
  C5  nuisance={amplitude}: efficient weights == demeaned -2 log k
      exactly (log-periodogram-regression / Whittle shape).
"""

import numpy as np
from scipy.optimize import minimize

np.random.seed(0)


# ---------------- Model ----------------
def kgrid(L):
    j = np.arange(1, L // 2)
    return 2 * np.pi * j / L


def logS(k, th):
    a, nu, nu2, om = th
    return nu - (1 + 2 * a) * np.log(k) + np.log1p(nu2 * k ** (-om))


def grads(k, th):
    a, nu, nu2, om = th
    lk = np.log(k)
    kw = k ** (-om)
    den = 1.0 + nu2 * kw
    ga = -2.0 * lk
    gn = np.ones_like(k)
    g2 = kw / den
    gw = -nu2 * kw * lk / den
    return np.column_stack([ga, gn, g2, gw])  # cols: alpha, nu, nu2, omega


# KL between per-mode complex circular Gaussians CN(0,S0) vs CN(0,S1):
# per mode: log(S1/S0) + S0/S1 - 1 = r + exp(-r) - 1, r = log S1 - log S0
def KL(k, th0, th1):
    r = logS(k, th1) - logS(k, th0)
    return np.sum(np.expm1(-r) + r)


def fd_hessian(k, th0, idx, h):
    th0 = np.asarray(th0, float)
    m = len(idx)
    H = np.zeros((m, m))
    for a in range(m):
        for b in range(a, m):
            def pert(sa, sb):
                t = th0.copy()
                t[idx[a]] += sa * h
                t[idx[b]] += sb * h
                return KL(k, th0, t)

            if a == b:
                t1 = th0.copy(); t1[idx[a]] += h
                t2 = th0.copy(); t2[idx[a]] -= h
                H[a, a] = (KL(k, th0, t1) + KL(k, th0, t2)) / h ** 2
            else:
                H[a, b] = (pert(1, 1) - pert(1, -1) - pert(-1, 1)
                           + pert(-1, -1)) / (4 * h ** 2)
                H[b, a] = H[a, b]
    return H


L = 256
k = kgrid(L)
print("=" * 70)
print("C1: Fisher = Gram matrix (convention factor)")
print("=" * 70)
for label, th0, idx in [
    ("4-param, nu2=1e-2", (0.35, 0.0, 1e-2, 0.5), [0, 1, 2, 3]),
    ("3-param (a,nu,nu2), nu2=0", (0.35, 0.0, 0.0, 0.5), [0, 1, 2]),
]:
    X = grads(k, th0)[:, idx]
    G = X.T @ X
    for h in (1e-2, 1e-3):
        H = fd_hessian(k, th0, idx, h)
        c = np.sum(H * G) / np.sum(G * G)  # best-fit scalar H ~= c*G
        mask = np.abs(G) > 1e-12 * np.max(np.abs(G))
        relerr = np.max(np.abs(H[mask] / (c * G[mask]) - 1))
        print(f"  {label:28s} h={h:.0e}: fitted constant c={c:.8f}, "
              f"max rel err |H/(cG)-1|={relerr:.3e}")

# Monte Carlo score covariance check (E|h_k|^2 = S)
th0 = np.array([0.35, 0.0, 1e-2, 0.5])
X = grads(k, th0)
N = 400000
Z = (np.random.randn(N, len(k)) ** 2 + np.random.randn(N, len(k)) ** 2) / 2.0
U_scores = (Z - 1.0) @ X
Cmc = U_scores.T @ U_scores / N
G = X.T @ X
cm = np.sum(Cmc * G) / np.sum(G * G)
print(f"  MC score-covariance (N={N}): fitted constant c={cm:.5f} "
      f"(sampling err ~{2/np.sqrt(N):.1e}), "
      f"max rel dev vs Gram={np.max(np.abs(Cmc/G - 1)):.3e}")

print()
print("=" * 70)
print("C2: Schur complement = squared projection residual")
print("=" * 70)


def schur_proj(X, t, n):
    G = X.T @ X
    Ia = G[t, t]
    Ian = G[t, n]
    Inn = G[np.ix_(n, n)]
    Ieff = Ia - Ian @ np.linalg.solve(Inn, Ian)
    beta, *_ = np.linalg.lstsq(X[:, n], X[:, t], rcond=None)
    r = X[:, t] - X[:, n] @ beta
    return Ieff, r @ r, Ia, r, np.linalg.cond(Inn)


for label, th0, n in [
    ("nuisance=(nu,nu2), om fixed, nu2=0", (0.35, 0., 0., 0.5), [1, 2]),
    ("nuisance=(nu,nu2), om fixed, nu2=1e-4", (0.35, 0., 1e-4, 0.5), [1, 2]),
    ("nuisance=(nu,nu2,om), nu2=1e-2", (0.35, 0., 1e-2, 0.5), [1, 2, 3]),
    ("nuisance=(nu,nu2,om), nu2=1e-1", (0.35, 0., 1e-1, 0.5), [1, 2, 3]),
]:
    Xf = grads(kgrid(256), np.array(th0))
    Ieff, rr, Ia, r, cond = schur_proj(Xf, 0, n)
    print(f"  {label:38s} I_eff(Schur)={Ieff:.10f}  ||resid||^2={rr:.10f}  "
          f"rel diff={abs(Ieff-rr)/rr:.2e}  I_aa={Ia:.4f}  "
          f"0<=Ieff<=Iaa: {0 <= Ieff <= Ia}  cond(Inn)={cond:.1e}")

print()
print("=" * 70)
print("C3: collinearity as om->0 (nuisance = nu, nu2 at nu2=0)")
print("=" * 70)
oms = [1.5, 1.0, 0.5, 0.25, 0.1, 0.05, 0.02]
hdr = " | ".join(f"L={LL}: angle(deg), Ieff/Iaa" for LL in (64, 256, 1024))
print(f"  {'om':>6s} | " + hdr + " |  R^2(k^-om ~ a+b*logk, L=256)")
for om in oms:
    row = f"  {om:6.2f} | "
    for LL in (64, 256, 1024):
        kk = kgrid(LL)
        Xo = grads(kk, np.array([0.35, 0., 0., om]))
        Ieff, rr, Ia, r, _ = schur_proj(Xo, 0, [1, 2])
        ang = np.degrees(np.arcsin(np.sqrt(max(Ieff, 0) / Ia)))
        row += f"{ang:8.4f}, {Ieff/Ia:.3e} | "
    kk = kgrid(256)
    lk = np.log(kk)
    kw = kk ** (-om)
    A = np.column_stack([np.ones_like(kk), lk])
    coef, *_ = np.linalg.lstsq(A, kw, rcond=None)
    ss_res = np.sum((kw - A @ coef) ** 2)
    ss_tot = np.sum((kw - kw.mean()) ** 2)
    row += f" {1 - ss_res/ss_tot:.8f}"
    print(row)

print("  angle vs L at om=0.1:")
prev = None
for LL in (64, 128, 256, 512, 1024, 4096, 16384):
    kk = kgrid(LL)
    Xo = grads(kk, np.array([0.35, 0., 0., 0.1]))
    Ieff, rr, Ia, r, _ = schur_proj(Xo, 0, [1, 2])
    ang = np.degrees(np.arcsin(np.sqrt(Ieff / Ia)))
    s = (f"    L={LL:6d}: angle={ang:8.4f} deg, "
         f"Ieff/Iaa={Ieff/Ia:.4e}, Ieff={Ieff:.4e}")
    if prev:
        s += f"  Ieff ratio vs prev L={Ieff/prev:.3f}"
    prev = Ieff
    print(s)

print()
print("=" * 70)
print("C4: minimax weights, two-point nu2 in {-U,+U}, nu profiled")
print("=" * 70)
k = kgrid(256)
lk = np.log(k)
xa = -2 * lk
one = np.ones_like(k)
x2 = k ** (-0.5)  # base nu2=0, om=0.5


def resid_norm(target, Xn):
    beta, *_ = np.linalg.lstsq(Xn, target, rcond=None)
    r = target - Xn @ beta
    return r / (r @ target)  # normalized so w.xa = 1 (note r.xa = r.r)


w_eff = resid_norm(xa, np.column_stack([one, x2]))  # projects out nu AND nu2
w_nu = resid_norm(xa, one[:, None])                  # projects out nu only


def minimax_w(U):
    A = np.eye(len(k)) + U * U * np.outer(x2, x2)
    C = np.vstack([xa, one])
    Ainv_Ct = np.linalg.solve(A, C.T)
    lam = np.linalg.solve(C @ Ainv_Ct, np.array([1.0, 0.0]))
    return Ainv_Ct @ lam


def cosim(u, v):
    return u @ v / np.sqrt((u @ u) * (v @ v))


Us = [0.0, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1e4]
print(f"  {'U':>8s} {'cos(w,w_eff)':>14s} {'cos(w,w_nu)':>13s} "
      f"{'worst-risk':>12s} {'w.x2':>12s}")
ws = {}
for U in Us:
    w = minimax_w(U)
    ws[U] = w
    risk = w @ w + U * U * (w @ x2) ** 2
    print(f"  {U:8.0e} {cosim(w, w_eff):14.8f} {cosim(w, w_nu):13.8f} "
          f"{risk:12.6f} {w @ x2:12.4e}")
r_eff = xa - np.column_stack([one, x2]) @ np.linalg.lstsq(
    np.column_stack([one, x2]), xa, rcond=None)[0]
r_nu = xa - one * np.mean(xa)
print(f"  reference variances: 1/I_eff(nu,nu2) = {1/(r_eff@r_eff):.6f},  "
      f"1/I_eff(nu only) = {1/(r_nu@r_nu):.6f}")
print("  continuity ||w(U_next)-w(U)||:",
      ", ".join(f"{np.linalg.norm(ws[Us[i+1]] - ws[Us[i]]):.3e}"
                for i in range(len(Us) - 1)))

U = 1.0
fun = lambda w: w @ w + U * U * (w @ x2) ** 2
cons = [{'type': 'eq', 'fun': lambda w: w @ xa - 1},
        {'type': 'eq', 'fun': lambda w: w @ one}]
res = minimize(fun, ws[1.0] + 1e-3 * np.random.randn(len(k)),
               constraints=cons, method='SLSQP',
               options={'maxiter': 500, 'ftol': 1e-14})
print(f"  scipy SLSQP check U=1: reldist to closed form = "
      f"{np.linalg.norm(res.x - ws[1.0])/np.linalg.norm(ws[1.0]):.3e}, "
      f"risks {fun(res.x):.8f} vs {fun(ws[1.0]):.8f}")

print()
print("=" * 70)
print("C5: Whittle sanity (nuisance = nu only)")
print("=" * 70)
r5 = xa - one * np.mean(xa)          # residual of xa onto span{1}
target = -2 * (lk - lk.mean())       # demeaned -2 log k
print(f"  corr(residual weights, demeaned -2 log k) = "
      f"{np.corrcoef(r5, target)[0, 1]:.15f}")
print(f"  max abs elementwise diff = {np.max(np.abs(r5 - target)):.3e}")
