"""Experiment 00 — baseline reproduction (the Phase-1 correctness gate).

PREREGISTERED GATES (immutable once this file is committed; see
docs/METHODOLOGY.md #1):

  G-00-1 (spectrum):  sampled ensemble spectrum matches L*S(k); max
                      per-band relative error < 3x the MC standard error.
                      [parent reference: exp81 G-B1, 4.4% vs SEM 1.6%]
  G-00-2 (slope):     nu2=0 ladder recovers alpha=(z-1)/2; asymptotic
                      design-ladder slope within 1e-3 of target at all
                      three z values used in the parent gate.
  G-00-3 (KL/FIM):    analytic KL matches empirical log-likelihood-ratio
                      within 3 SEM; FIM finite-difference relative error
                      < 1e-6.
  G-00-4 (baselines): retrained summary MLP and raw-field CNN reach
                      FIM-ratios within 10% of the inherited values
                      (legacy/baseline_results_exp81.json: CNN 1.15x raw
                      ceiling, MLP 1.50x summary ceiling), each model
                      graded against ITS OWN ceiling.

FAILURE HANDLING: a failed gate stands in results/00_report.md. Diagnose in
"Post-hoc notes"; corrected criteria go in experiment 00b, preregistered.

Nothing in this repo proceeds until 00 passes: this experiment is
simultaneously the correctness check of the extraction and the proof that
the testbed runs independently of the parent repository.

IMPLEMENTATION NOTES (Stage 0.1, 2026-07-08 — criteria above untouched):
- Gates G-00-1..3 replicate the parent gate loops (gate_b1/b2/b3 in
  legacy/testbed_source.py) with IDENTICAL RNG seeds and sampling order,
  so the reference values in legacy/testbed_gates_exp81.json should be
  reproduced to floating-point/MC identity. Library functions come from
  the frozen legacy module loaded at runtime; legacy/ is never edited.
- The parent's matplotlib overlay figure is omitted (headless port); the
  quantitative band checks that feed the gate are retained in full.
- G-00-4 is executed by the restart-safe multi-seed companion experiment
  00b after 00a passes. If results/00b_baselines.json exists, this ledger
  imports its verdict; otherwise G-00-4 remains PENDING.
- Ordering per preregistration: G-00-1..3 do not depend on the FIM
  estimator and may run before 00a.

Outputs: results/00_gates.json (same fields as the parent reference for
direct comparison, plus per-gate G-00 criterion evaluations and deltas vs
legacy/testbed_gates_exp81.json), results/00_report.md (findings only).
"""

import importlib.util
import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
LEGACY_SRC = ROOT / "legacy" / "testbed_source.py"
LEGACY_REF = ROOT / "legacy" / "testbed_gates_exp81.json"
RESULTS = ROOT / "results"


def load_legacy():
    spec = importlib.util.spec_from_file_location(
        "certinv_legacy_testbed", LEGACY_SRC)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["certinv_legacy_testbed"] = mod
    spec.loader.exec_module(mod)
    return mod


# ------------------------------------------------------------- G-00-1 --
def gate_00_1(mod, n_seeds=4000, Ls=(32, 64, 128, 256)):
    """Parent gate_b1 loops, identical seeds; figure omitted.

    G-00-1 criterion: EVERY band's |rel_err| < 3 * that band's mc_sem_rel.
    """
    z, D, nu, nu2, om = 2.0, 1.0, 1.0, 0.6, 1.0
    out = {}
    for L in Ls:
        rng = np.random.default_rng(1000 + L)
        _, k = mod.k_grid(L)
        S_theory = mod.spectrum(k, z, D, nu, nu2, om)
        Sigma_theory = L * S_theory
        acc = np.zeros_like(k)
        for _ in range(n_seeds):
            c, _, _ = mod.sample_modes(L, z, D, nu, nu2, om, rng)
            acc += np.abs(c) ** 2
        Sigma_emp = acc / n_seeds
        n_bands = min(4, len(k))
        edges = np.unique(np.geomspace(1, len(k), n_bands + 1).astype(int))
        band_errs = []
        for i in range(len(edges) - 1):
            sl = slice(edges[i],
                       edges[i + 1] if i + 2 < len(edges) else len(k))
            if edges[i] >= len(k):
                continue
            emp = Sigma_emp[sl].mean()
            th = Sigma_theory[sl].mean()
            mc_sem_rel = 1.0 / np.sqrt(n_seeds * max(1, sl.stop - sl.start))
            band_errs.append({
                "n_range": [int(edges[i]),
                            int(edges[i + 1] if i + 2 < len(edges)
                                else len(k))],
                "empirical_mean_Sigma": float(emp),
                "theory_Sigma": float(th),
                "rel_err": float(emp / th - 1.0),
                "mc_sem_rel": float(mc_sem_rel),
            })
        out[str(L)] = band_errs

    max_rel_err = max(abs(b["rel_err"]) for L in out for b in out[L])
    max_sem = max(b["mc_sem_rel"] for L in out for b in out[L])
    per_band_ok = all(abs(b["rel_err"]) < 3.0 * b["mc_sem_rel"]
                      for L in out for b in out[L])
    worst_ratio = max(abs(b["rel_err"]) / b["mc_sem_rel"]
                      for L in out for b in out[L])
    return {
        "params": {"z": z, "D": D, "nu": nu, "nu2": nu2, "omega_tilde": om},
        "n_seeds": n_seeds, "Ls": list(Ls),
        "band_checks": out, "figure": None,
        "max_rel_err": float(max_rel_err),
        "max_mc_sem_rel": float(max_sem),
        "g00_criterion": "per-band |rel_err| < 3*mc_sem_rel",
        "g00_worst_ratio_err_over_sem": float(worst_ratio),
        "pass": bool(per_band_ok),
    }


# ------------------------------------------------------------- G-00-2 --
def gate_00_2(mod, n_seeds=3000, zs=(1.7, 2.0, 2.3)):
    """Parent gate_b2 loops, identical seeds.

    G-00-2 criterion: |alpha_asymptotic - target_alpha| < 1e-3 at all zs.
    MC ladder quantities are reproduced for comparison with the parent
    reference (parent's own 4-sigma MC consistency check also evaluated,
    reported as 'mc_logmean_matches_exact_design').
    """
    DESIGN = mod.DESIGN
    D, nu, nu2, om = 1.0, 1.0, 0.0, 1.0
    out = {}
    for z in zs:
        target_alpha = mod.alpha_of_z(z)
        w2_exact = np.array(
            [mod.exact_W2(L, z, D, nu, nu2, om) for L in DESIGN])
        slope_exact = np.polyfit(np.log(DESIGN), np.log(w2_exact), 1)[0]

        Ls_asym = np.geomspace(1e5, 1e8, 8)
        w2_asym = np.array(
            [mod.exact_W2(L, z, D, nu, nu2, om) for L in Ls_asym])
        slope_asym = np.polyfit(np.log(Ls_asym), np.log(w2_asym), 1)[0]

        rng = np.random.default_rng(2000 + int(z * 10))
        w2_seeds = {L: [] for L in DESIGN}
        for L in DESIGN:
            for _ in range(n_seeds):
                h, _, _, _ = mod.sample_field(int(L), z, D, nu, nu2, om, rng)
                w2_seeds[L].append(np.mean(h ** 2))
        log_mean_w2 = np.array(
            [np.log(np.mean(w2_seeds[L])) for L in DESIGN])
        mean_log_w2 = np.array(
            [np.mean(np.log(w2_seeds[L])) for L in DESIGN])
        sem_log_mean = np.array([
            np.std(w2_seeds[L], ddof=1) / np.sqrt(n_seeds)
            / np.mean(w2_seeds[L]) for L in DESIGN])

        slope_logmean, _ = np.polyfit(np.log(DESIGN), log_mean_w2, 1)
        slope_meanlog, _ = np.polyfit(np.log(DESIGN), mean_log_w2, 1)
        X = np.vstack([np.log(DESIGN), np.ones_like(DESIGN)]).T
        Wt = np.diag(1.0 / sem_log_mean ** 2)
        cov = np.linalg.inv(X.T @ Wt @ X)
        slope_sem = np.sqrt(cov[0, 0])

        out[str(z)] = {
            "target_alpha": float(target_alpha),
            "alpha_exact_design": float(slope_exact / 2.0),
            "alpha_asymptotic": float(slope_asym / 2.0),
            "alpha_mc_logmean_design": float(slope_logmean / 2.0),
            "alpha_mc_logmean_sem": float(slope_sem / 2.0),
            "alpha_mc_meanlog_naive": float(slope_meanlog / 2.0),
            "intrinsic_finite_window_bias":
                float(slope_exact / 2.0 - target_alpha),
            "jensen_bias_meanlog_minus_logmean":
                float(slope_meanlog / 2.0 - slope_exact / 2.0),
        }

    g00_ok = all(abs(v["alpha_asymptotic"] - v["target_alpha"]) < 1e-3
                 for v in out.values())
    mc_ok = all(abs(v["alpha_mc_logmean_design"] - v["alpha_exact_design"])
                < 4 * v["alpha_mc_logmean_sem"] for v in out.values())
    return {
        "per_z": out,
        "asymptotic_matches_target": bool(g00_ok),
        "mc_logmean_matches_exact_design": bool(mc_ok),
        "g00_criterion": "|alpha_asymptotic - target| < 1e-3 at all z",
        "pass": bool(g00_ok),
    }


# ------------------------------------------------------------- G-00-3 --
def gate_00_3(mod, n_seeds=6000, L=64):
    """Parent gate_b3 loops, identical seeds.

    G-00-3 criteria: |KL_empirical - KL_analytic| < 3*SEM, and FIM
    finite-difference relative error < 1e-6.
    """
    p1 = (2.0, 1.0, 1.0, 0.6, 1.0)
    p2 = (2.1, 1.2, 0.9, 0.3, 1.4)
    _, k = mod.k_grid(L)
    S1 = mod.spectrum(k, *p1)
    S2 = mod.spectrum(k, *p2)
    Sigma1 = L * S1
    Sigma2 = L * S2
    kl_analytic = mod.kl_modes(L, p1, p2)

    rng = np.random.default_rng(3000)
    llrs = []
    for _ in range(n_seeds):
        c, _, _ = mod.sample_modes(L, *p1, rng)
        ll1 = mod.loglik_modes(c, Sigma1)
        ll2 = mod.loglik_modes(c, Sigma2)
        llrs.append(ll1 - ll2)
    llrs = np.array(llrs)
    emp_mean = float(llrs.mean())
    emp_sem = float(llrs.std(ddof=1) / np.sqrt(n_seeds))
    rel_err = abs(emp_mean - kl_analytic) / abs(kl_analytic)

    z0, D0, nu0, nu20, om0 = 2.0, 1.0, 1.0, 0.5, 1.0
    dz = 1e-5
    _, kk = mod.k_grid(96)
    S_plus = mod.spectrum(kk, z0 + dz, D0, nu0, nu20, om0 - dz)
    S_minus = mod.spectrum(kk, z0 - dz, D0, nu0, nu20, om0 + dz)
    fd = (np.log(S_plus) - np.log(S_minus)) / dz
    closed = mod.dlnS_dalpha_formula(kk, z0, nu0, nu20, om0)
    fim_rel_err = float(np.max(np.abs(fd - closed) / np.abs(closed)))

    kl_ok = abs(emp_mean - kl_analytic) < 3.0 * emp_sem
    fim_ok = fim_rel_err < 1e-6
    return {
        "p1": list(p1), "p2": list(p2), "L": L, "n_seeds": n_seeds,
        "kl_analytic": float(kl_analytic),
        "kl_empirical_mean": emp_mean,
        "kl_empirical_sem": emp_sem,
        "rel_err": float(rel_err),
        "fim_finite_diff_rel_err": fim_rel_err,
        "g00_criterion": "|KL_emp - KL_analytic| < 3*SEM and fim_fd < 1e-6",
        "kl_within_3_sem": bool(kl_ok),
        "fim_fd_below_1e-6": bool(fim_ok),
        "pass": bool(kl_ok and fim_ok),
    }


# ------------------------------------------------------- reference diff --
def diff_vs_reference(rep):
    """Deltas of key quantities vs legacy/testbed_gates_exp81.json."""
    ref = json.loads(LEGACY_REF.read_text())
    d = {}
    d["g1_max_rel_err_delta"] = (rep["gate_b1"]["max_rel_err"]
                                 - ref["gate_b1"]["max_rel_err"])
    d["g2_alpha_mc_logmean_delta_per_z"] = {
        z: (rep["gate_b2"]["per_z"][z]["alpha_mc_logmean_design"]
            - ref["gate_b2"]["per_z"][z]["alpha_mc_logmean_design"])
        for z in ref["gate_b2"]["per_z"]}
    d["g3_kl_empirical_delta"] = (rep["gate_b3"]["kl_empirical_mean"]
                                  - ref["gate_b3"]["kl_empirical_mean"])
    d["g3_kl_analytic_delta"] = (rep["gate_b3"]["kl_analytic"]
                                 - ref["gate_b3"]["kl_analytic"])
    return d


def main():
    RESULTS.mkdir(exist_ok=True)
    mod = load_legacy()

    rep = {}
    print("[00] running G-00-1 (spectrum)...", flush=True)
    rep["gate_b1"] = gate_00_1(mod)
    print(f"[00] G-00-1 pass={rep['gate_b1']['pass']} "
          f"worst err/sem={rep['gate_b1']['g00_worst_ratio_err_over_sem']:.2f}",
          flush=True)

    print("[00] running G-00-2 (slope)...", flush=True)
    rep["gate_b2"] = gate_00_2(mod)
    print(f"[00] G-00-2 pass={rep['gate_b2']['pass']}", flush=True)

    print("[00] running G-00-3 (KL/FIM)...", flush=True)
    rep["gate_b3"] = gate_00_3(mod)
    print(f"[00] G-00-3 pass={rep['gate_b3']['pass']}", flush=True)

    baseline_path = RESULTS / "00b_baselines.json"
    if baseline_path.exists():
        baseline_report = json.loads(baseline_path.read_text())
        rep["gate_b4_baselines"] = {
            "status": baseline_report["status"],
            "pass": baseline_report["pass"],
            "source": "results/00b_baselines.json",
            "ratios": baseline_report["ratios"],
            "gates": baseline_report["gates"],
            "estimand_warning": baseline_report["estimand_warning"],
        }
        gate_4_status = bool(baseline_report["pass"])
    else:
        rep["gate_b4_baselines"] = {
            "status": "PENDING",
            "reason": "Run experiment 00b seeds 0..4 and aggregate.",
        }
        gate_4_status = "PENDING (00b not aggregated)"
    rep["deltas_vs_parent_reference"] = diff_vs_reference(rep)
    rep["g00_status"] = {
        "G-00-1": rep["gate_b1"]["pass"],
        "G-00-2": rep["gate_b2"]["pass"],
        "G-00-3": rep["gate_b3"]["pass"],
        "G-00-4": gate_4_status,
    }

    (RESULTS / "00_gates.json").write_text(json.dumps(rep, indent=1))

    d = rep["deltas_vs_parent_reference"]
    lines = [
        "# Experiment 00 — gate ledger (findings only)",
        "",
        "Run: 2026-07-08, clean-repo port, sandbox Linux, numpy "
        + np.__version__ + ". Same RNG seeds/loop order as parent gates.",
        "",
        "| gate | criterion | outcome |",
        "|---|---|---|",
        f"| G-00-1 | per-band \\|rel_err\\| < 3*SEM | "
        f"{'PASS' if rep['gate_b1']['pass'] else 'FAIL'} "
        f"(worst err/SEM = "
        f"{rep['gate_b1']['g00_worst_ratio_err_over_sem']:.2f}; "
        f"max rel err = {rep['gate_b1']['max_rel_err']:.4f}) |",
        f"| G-00-2 | \\|alpha_asym - target\\| < 1e-3, all z | "
        f"{'PASS' if rep['gate_b2']['pass'] else 'FAIL'} |",
        f"| G-00-3 | KL within 3 SEM; FIM FD < 1e-6 | "
        f"{'PASS' if rep['gate_b3']['pass'] else 'FAIL'} "
        f"(KL rel err = {rep['gate_b3']['rel_err']:.4f}; "
        f"FIM FD = {rep['gate_b3']['fim_finite_diff_rel_err']:.2e}) |",
        f"| G-00-4 | historical ratios within 10% of inherited | "
        f"{rep['gate_b4_baselines']['status']} (five seeds; diagnostic, not "
        f"information fraction) |",
        "",
        "## Reproduction deltas vs parent reference "
        "(legacy/testbed_gates_exp81.json)",
        "",
        f"- G1 max_rel_err delta: {d['g1_max_rel_err_delta']:.3e}",
        f"- G2 alpha_mc_logmean deltas: "
        + ", ".join(f"z={z}: {v:.3e}"
                    for z, v in
                    d["g2_alpha_mc_logmean_delta_per_z"].items()),
        f"- G3 KL analytic delta: {d['g3_kl_analytic_delta']:.3e}; "
        f"KL empirical delta: {d['g3_kl_empirical_delta']:.3e}",
        "",
        "Deviations from parent gate outputs: matplotlib overlay figure "
        "omitted (headless port); all quantitative fields retained.",
        "",
        "## Post-hoc notes",
        "",
        "(none)",
    ]
    (RESULTS / "00_report.md").write_text("\n".join(lines))
    print("[00] wrote results/00_gates.json and results/00_report.md",
          flush=True)


if __name__ == "__main__":
    main()
