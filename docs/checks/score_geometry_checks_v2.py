"""Corrected geometry checks — TRUE testbed family (v2, 2026-07-08).

Supersedes score_geometry_checks.py for all quantitative statements.
v1 used a stand-in family log(1 + nu2 k^(-om)) whose correction GROWS in
the infrared; the actual simulator (legacy/testbed_source.py) is

    S(k) = D / (nu k^z + nu2 k^(z+om))
    log S = log D - z log k - log(nu + nu2 k^(+om))

whose correction k^(+om) VANISHES in the infrared — a genuine
irrelevant-type correction. Caught by external review (GPT, 2026-07-08).

Charts: A = (alpha, om): d logS/d alpha |_om = -2 log k (exact, nuisance-
independent). B = legacy (alpha, zeta=z+om): -2 log k * nu/(nu+nu2 k^om)
(this is legacy dlnS_dalpha_formula's convention, documented there).

FINDINGS (this run, numpy 2.2.6, L=256 base z=2, nu=1):
1. GPT's numbers verified exactly: I_aa = 457.34 (chart A) vs 269.40
   (chart B) at nu2=0.5, om=1 — a 41% chart dependence in the NAIVE
   no-nuisance Fisher information.
2. CHART INVARIANCE OF THE CERTIFIED OBJECT: with om in the nuisance set,
   I_eff is identical in both charts (9.781 / 1.033 / 0.073 at
   om=1/0.5/0.25) because the two alpha-directions differ exactly by
   2*g_om, an element of the nuisance span. The parameterization
   ambiguity lives ONLY in the naive I_aa; the nuisance-adjusted
   certificate is chart-robust. (Standing check: verify gA - gB = 2*g_om
   and I_eff chart-equality in every ported computation.)
3. Angle->0 as om->0 SURVIVES on the true family (I_eff/I_aa ~ om^2:
   7.6e-2 @ om=0.5, 4.3e-3 @ 0.1, 1.8e-4 @ 0.02; mechanism R^2 of
   k^om ~ a + b log k -> 0.9998). The hardness-knob claim stands.
4. L-SCALING VERDICT INVERTED vs v1: on the true family relative
   identifiability IMPROVES with L (Ieff/Iaa: 1.4e-2 @ L=64 ->
   3.7e-2 @ L=8192; absolute I_eff ~ L). The correction contaminates the
   UV end; added IR modes are clean. The referee's "relevant-type
   crossover" verdict (SCORE_GEOMETRY_II SS3/II.3) applied to the v1
   stand-in and is WITHDRAWN for the actual testbed, which is the
   physically sensible irrelevant-correction case after all.
"""

import numpy as np


def kgrid(L):
    n = np.arange(1, int(L) // 2)
    return 2 * np.pi * n / L


def dirs(k, z, D, nu, nu2, om):
    """Score directions d log S / d theta_i for the TRUE family."""
    lk = np.log(k)
    den = nu + nu2 * k ** om
    g_alpha_A = -2 * lk                    # chart A: om fixed
    g_alpha_B = -2 * lk * nu / den         # chart B: z+om fixed (legacy)
    g_D = np.ones_like(k)                  # d/d log D (amplitude)
    g_nu = -1.0 / den
    g_nu2 = -(k ** om) / den
    g_om = -nu2 * k ** om * lk / den
    return g_alpha_A, g_alpha_B, g_D, g_nu, g_nu2, g_om


def proj_resid(t, N):
    beta, *_ = np.linalg.lstsq(N, t, rcond=None)
    return t - N @ beta


if __name__ == "__main__":
    k = kgrid(256)

    print("== chart dependence of naive I_aa (GPT issue 2) ==")
    gA, gB, gD, gnu, gnu2, gom = dirs(k, 2.0, 1.0, 1.0, 0.5, 1.0)
    print("I_aa chart A (om fixed)          :", round(float(gA @ gA), 2))
    print("I_aa chart B (z+om fixed, legacy):", round(float(gB @ gB), 2))
    # gA - gB == 2*g_om (difference lies in the nuisance span)
    print("max|gA - gB - 2*g_om| =",
          float(np.max(np.abs(gA - gB - 2 * gom))))

    print("\n== chart invariance of I_eff (om in nuisance set, nu2=0.5) ==")
    for om in (1.0, 0.5, 0.25):
        gA, gB, gD, gnu, gnu2, gom = dirs(k, 2.0, 1.0, 1.0, 0.5, om)
        N = np.column_stack([gD, gnu, gnu2, gom])
        for name, g in (("A", gA), ("B", gB)):
            r = proj_resid(g, N)
            print(f"  om={om}: chart {name}: Iaa={float(g@g):8.2f} "
                  f"Ieff={float(r@r):8.3f}")

    print("\n== hardness knob on true family (nu2=0 base, span {1, k^om}) ==")
    for om in (1.5, 1.0, 0.5, 0.25, 0.1, 0.05, 0.02):
        gA, _, gD, _, gnu2, _ = dirs(k, 2.0, 1.0, 1.0, 0.0, om)
        r = proj_resid(gA, np.column_stack([gD, gnu2]))
        Ieff, Iaa = float(r @ r), float(gA @ gA)
        ang = np.degrees(np.arcsin(np.sqrt(Ieff / Iaa)))
        print(f"  om={om:5.2f}: angle={ang:8.4f} deg  Ieff/Iaa={Ieff/Iaa:.3e}")

    print("\n== L-scaling at om=0.25 (chart A, nu2=0 base) ==")
    for L in (64, 256, 1024, 8192):
        k2 = kgrid(L)
        gA, _, gD, _, gnu2, _ = dirs(k2, 2.0, 1.0, 1.0, 0.0, 0.25)
        r = proj_resid(gA, np.column_stack([gD, gnu2]))
        print(f"  L={L:5d}: Ieff/Iaa={float(r@r)/float(gA@gA):.4e} "
              f"Ieff={float(r@r):.3f}")
