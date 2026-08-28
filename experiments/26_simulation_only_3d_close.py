"""Experiment 26 — simulation-only 3D close of F-18.

Successor to F-18; does not rewrite F-18. One shared 3D spectral-power encoder
on the alpha-by-correction rectangle, trained on simulated fields only.

No Stage-1 population smooth-max. No copying an Exp-22 optimized subspace.
No analytic forward-pass centering. No exact population q-loss during sim.
Population q is evaluation-only via analytic_linear_score_certificate after freeze.

Init is random Linear (Exp 18 class) or pooled score-weight SVD, selected by
certificates Q1. Sim loss is simulated efficient-score MSE and/or a batch q-hat
from simulated scores, selected by certificates Q2.

Gates: G-26-0 signoff blocking; G-26-1 five finite runs; G-26-2 all 125 q_lower
>= 0.80; G-26-3 PSD; G-26-4 100 held-out q_lower >= 0.80; G-26-5 worst-seed-q
CV < 5%; G-26-6 optional population-bar match min q_lower >= 0.998022.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys


ROOT = pathlib.Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
SIGNOFF_PATH = RESULTS / "26_certificates_signoff.json"

CLAIM_BOUNDARY = (
    "simulation-only: no analytic centering, no population q-loss during training; "
    "success does not retire F-18's original FAIL row"
)
SUPERVISION_SCOPE = (
    "simulated fields only; population q is evaluation-only via "
    "analytic_linear_score_certificate after freeze"
)
POPULATION_BAR = 0.998022
BOTTLENECK_DIM = 3
N_STEPS = 600
BATCH_SIZE_PER_POINT = 32
ENCODER_LR = 1e-4
HEAD_LR = 1e-3
SEEDS = tuple(range(5))
TRAINING_COORDINATES = (
    (0.35, -0.25),
    (0.35, 0.25),
    (0.5, 0.0),
    (0.65, -0.25),
    (0.65, 0.25),
)
ALPHAS = (0.35, 0.425, 0.5, 0.575, 0.65)
CORRECTIONS = (-0.25, -0.125, 0.0, 0.125, 0.25)
COORDINATES = tuple(
    (alpha, correction) for alpha in ALPHAS for correction in CORRECTIONS
)
ALLOWED_SIM_LOSSES = (
    "efficient_score_mse",
    "simulated_smooth_max_q",
    "either",
)


class UnsignedProtocolError(RuntimeError):
    """G-26-0: certificates have not signed this protocol."""


def path(seed: int) -> pathlib.Path:
    return RESULTS / f"26_simulation_only_seed{seed}.json"


def load_signoff() -> dict:
    if not SIGNOFF_PATH.is_file():
        raise UnsignedProtocolError(
            f"G-26-0 blocking: missing {SIGNOFF_PATH}. "
            "CI certificates must sign the protocol before any run."
        )
    payload = json.loads(SIGNOFF_PATH.read_text())
    if payload.get("signed") is not True:
        raise UnsignedProtocolError(
            "G-26-0 blocking: signoff file exists but signed is not true."
        )
    signature = payload.get("signature")
    signer = payload.get("signer")
    if not signature or not signer:
        raise UnsignedProtocolError(
            "G-26-0 blocking: signoff is unsigned (empty signer or signature)."
        )
    if payload.get("protocol") != "26_simulation_only_3d_close":
        raise UnsignedProtocolError(
            "G-26-0 blocking: signoff protocol field is not 26_simulation_only_3d_close."
        )
    answers = payload.get("answers") or {}
    if answers.get("Q3_population_q_and_centering_forbidden") is not True:
        raise UnsignedProtocolError(
            "G-26-0 blocking: Q3 must confirm population q and centering are forbidden."
        )
    if answers.get("Q4_g26_2_5_vs_g26_6_split_confirmed") is not True:
        raise UnsignedProtocolError(
            "G-26-0 blocking: Q4 must confirm the G-26-2..5 vs G-26-6 split."
        )
    if "Q1_svd_init_allowed" not in answers:
        raise UnsignedProtocolError("G-26-0 blocking: Q1_svd_init_allowed unanswered.")
    sim_loss = answers.get("Q2_sim_loss")
    if sim_loss not in ALLOWED_SIM_LOSSES:
        raise UnsignedProtocolError(
            "G-26-0 blocking: Q2_sim_loss must be efficient_score_mse, "
            "simulated_smooth_max_q, or either."
        )
    return payload


def require_signoff() -> dict:
    return load_signoff()


def selected_sim_loss(answers: dict) -> str:
    choice = answers["Q2_sim_loss"]
    if choice == "either":
        return "efficient_score_mse"
    return choice


def run_seed(seed: int, force: bool = False) -> dict:
    signoff = require_signoff()
    if path(seed).exists() and not force:
        return json.loads(path(seed).read_text())

    sys.path.insert(0, str(ROOT / "src"))
    import numpy as np
    import torch
    import torch.nn as nn

    from certinv.benchmark import BenchmarkTask, ParameterPoint
    from certinv.certification import analytic_linear_score_certificate
    from certinv.information import efficient_score_coefficients
    from certinv.learning import build_spectral_power_system, spectral_score_weight_matrix
    from certinv.structured import reference_wavenumber, sample_modes, score_modes, spectrum
    from certinv.testbed import field_from_modes, k_grid

    task = BenchmarkTask("fixed-omega-1-B-0.25", omega=1.0, correction_bound=0.25)
    reference = ParameterPoint(0.5, 0.0, 0.0)
    answers = signoff["answers"]
    sim_loss_name = selected_sim_loss(answers)

    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float32)
    RESULTS.mkdir(parents=True, exist_ok=True)

    def variance_ratio(point: ParameterPoint) -> np.ndarray:
        k_ref = reference_wavenumber(task.design)
        reference_params = reference.to_model(omega=task.omega)
        params = point.to_model(omega=task.omega)
        return np.concatenate(
            [
                spectrum(k_grid(L)[1], params, k_ref=k_ref)
                / spectrum(k_grid(L)[1], reference_params, k_ref=k_ref)
                for L in task.design
            ]
        )

    base = spectral_score_weight_matrix(task, reference, whiten=False)
    fisher = task.fisher(reference)
    eigenvalues, eigenvectors = np.linalg.eigh(fisher)
    coefficients = efficient_score_coefficients(fisher, target=0, nuisances=(1, 2))
    full_effective = task.effective_information(reference)
    ratios = {
        coordinate: variance_ratio(ParameterPoint(coordinate[0], 0.0, coordinate[1]))
        for coordinate in COORDINATES
    }

    model = build_spectral_power_system(
        task, reference, bottleneck_dim=BOTTLENECK_DIM, output_dim=1, seed=seed
    )
    if answers.get("Q1_svd_init_allowed") is True:
        inverse_sqrt = eigenvectors @ np.diag(eigenvalues ** -0.5) @ eigenvectors.T
        pooled = np.column_stack(
            [(base / ratios[c][:, None]) @ inverse_sqrt for c in COORDINATES]
        )
        left = np.linalg.svd(pooled, full_matrices=False)[0]
        with torch.no_grad():
            model.encoder.weight.copy_(
                torch.from_numpy(left[:, :BOTTLENECK_DIM].T.astype(np.float32))
            )
            model.encoder.bias.zero_()
    model.heads = nn.ModuleList(
        [nn.Linear(BOTTLENECK_DIM, 1) for _ in TRAINING_COORDINATES]
    )
    optimizer = torch.optim.Adam(
        [
            {"params": model.encoder.parameters(), "lr": ENCODER_LR},
            {"params": model.heads.parameters(), "lr": HEAD_LR},
        ]
    )
    simulation_rng = np.random.default_rng(seed + 3_700_000)
    k_ref = reference_wavenumber(task.design)
    training_points = [
        ParameterPoint(alpha, 0.0, correction)
        for alpha, correction in TRAINING_COORDINATES
    ]
    simulation_losses = []
    model.train()
    for _ in range(N_STEPS):
        point_mses = []
        point_qhats = []
        for head, point in zip(model.heads, training_points):
            params = point.to_model(omega=task.omega)
            fields = []
            scores = np.zeros((BATCH_SIZE_PER_POINT, 3))
            for L in task.design:
                modes = sample_modes(
                    L, params, simulation_rng, k_ref=k_ref, n=BATCH_SIZE_PER_POINT
                )
                fields.append(
                    torch.from_numpy(field_from_modes(modes, L).astype(np.float32))
                )
                scores += score_modes(modes, L, params, k_ref=k_ref)[:, :3]
            targets = torch.from_numpy(
                ((scores @ coefficients) / np.sqrt(full_effective))
                .astype(np.float32)[:, None]
            )
            representation = model.encode(tuple(fields))
            predictions = head(representation)
            point_mses.append(((predictions - targets) ** 2).mean())
            target_var = targets.var(unbiased=False) + 1e-8
            residual = ((predictions - targets) ** 2).mean()
            point_qhats.append(1.0 - residual / target_var)
        mse_loss = torch.stack(point_mses).mean()
        if sim_loss_name == "simulated_smooth_max_q":
            stacked = torch.stack(point_qhats)
            loss = 0.01 * torch.logsumexp(-stacked / 0.01, dim=0)
        else:
            loss = mse_loss
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        simulation_losses.append(float(mse_loss.item()))

    encoder = model.encoder.weight.detach().numpy().astype(float)
    evaluations = []
    residuals_psd = True
    q_overshoot = False
    for coordinate in COORDINATES:
        ratio = ratios[coordinate]
        certificate = analytic_linear_score_certificate(
            encoder,
            base / ratio[:, None],
            feature_covariance=ratio**2,
        )
        q_lower = float(certificate.information_fraction_lower_bound)
        residuals_psd &= certificate.minimum_residual_eigenvalue >= -1e-8
        if q_lower > 1.0:
            q_overshoot = True
        evaluations.append(
            {
                "alpha": coordinate[0],
                "correction": coordinate[1],
                "held_out": coordinate not in TRAINING_COORDINATES,
                "q_lower": q_lower,
                "minimum_residual_eigenvalue": float(
                    certificate.minimum_residual_eigenvalue
                ),
            }
        )
    final_worst_q = float(min(item["q_lower"] for item in evaluations))
    result = {
        "experiment": "26_simulation_only_3d_close",
        "seed": seed,
        "bottleneck_dim": BOTTLENECK_DIM,
        "init": (
            "score_weight_svd"
            if answers.get("Q1_svd_init_allowed") is True
            else "random_linear"
        ),
        "sim_loss": sim_loss_name,
        "final_worst_q": final_worst_q,
        "mean_last_100_simulation_mse": float(np.mean(simulation_losses[-100:])),
        "residuals_psd": bool(residuals_psd),
        "q_overshoot": bool(q_overshoot),
        "evaluations": evaluations,
        "supervision_scope": SUPERVISION_SCOPE,
        "claim_boundary": CLAIM_BOUNDARY,
    }
    path(seed).write_text(json.dumps(result, indent=2) + "\n")
    print(
        f"seed={seed}: final={final_worst_q:.6f} "
        f"mse={result['mean_last_100_simulation_mse']:.6f}",
        flush=True,
    )
    return result


def aggregate() -> dict:
    require_signoff()
    import numpy as np

    records = [json.loads(path(seed).read_text()) for seed in SEEDS]
    evaluations = [item for record in records for item in record["evaluations"]]
    worst_by_seed = np.asarray([record["final_worst_q"] for record in records])
    worst_cv = float(worst_by_seed.std(ddof=1) / worst_by_seed.mean())
    all_q = [item["q_lower"] for item in evaluations]
    any_overshoot = any(value > 1.0 for value in all_q) or any(
        record["q_overshoot"] for record in records
    )
    gates = {
        "G-26-0": {
            "pass": True,
            "required_for_f18_rectangle_close": True,
            "criterion": "certificates signoff exists and signed is true",
        },
        "G-26-1": {
            "pass": all(
                np.isfinite(item["mean_last_100_simulation_mse"]) for item in records
            ),
            "required_for_f18_rectangle_close": True,
            "criterion": "five finite 3D simulation-only runs",
        },
        "G-26-2": {
            "pass": all(item["q_lower"] >= 0.80 for item in evaluations),
            "required_for_f18_rectangle_close": True,
            "criterion": "all 125 analytic q_lower >= 0.80 (original F-18 bar)",
        },
        "G-26-3": {
            "pass": all(item["residuals_psd"] for item in records)
            and all(
                item["minimum_residual_eigenvalue"] >= -1e-8 for item in evaluations
            ),
            "required_for_f18_rectangle_close": True,
            "criterion": "all Fisher residuals PSD",
        },
        "G-26-4": {
            "pass": all(
                item["q_lower"] >= 0.80 for item in evaluations if item["held_out"]
            ),
            "required_for_f18_rectangle_close": True,
            "criterion": "all 100 held-out q_lower >= 0.80",
        },
        "G-26-5": {
            "pass": worst_cv < 0.05,
            "required_for_f18_rectangle_close": True,
            "criterion": "worst-cell seed CV < 5%",
        },
        "G-26-6": {
            "pass": all(item["q_lower"] >= POPULATION_BAR for item in evaluations),
            "required_for_f18_rectangle_close": False,
            "label": "population-bar match",
            "criterion": (
                f"min q_lower >= {POPULATION_BAR:.6f} across seeds "
                "(population-bar match; optional / stronger than F-18 rectangle)"
            ),
        },
    }
    rectangle_ids = ("G-26-0", "G-26-1", "G-26-2", "G-26-3", "G-26-4", "G-26-5")
    rectangle_closed = all(gates[name]["pass"] for name in rectangle_ids) and (
        not any_overshoot
    )
    population_bar_match = bool(gates["G-26-6"]["pass"]) and (not any_overshoot)
    passed = rectangle_closed
    if any_overshoot:
        disposition = "invalid_q_overshoot_audit_event"
    elif passed and population_bar_match:
        disposition = (
            "simulation_only_3d_closes_f18_rectangle_and_matches_population_bar"
        )
    elif passed:
        disposition = (
            "simulation_only_3d_closes_f18_rectangle_gates_not_population_bar_match"
        )
    else:
        disposition = "simulation_only_3d_f18_close_requires_iteration"
    report = {
        "experiment": "26_simulation_only_3d_close_aggregate",
        "records": records,
        "mean_final_worst_q": float(worst_by_seed.mean()),
        "minimum_final_worst_q": float(worst_by_seed.min()),
        "final_worst_q_cv": worst_cv,
        "q_overshoot_audit": bool(any_overshoot),
        "gates": gates,
        "rectangle_gates_closed": rectangle_closed,
        "population_bar_match": population_bar_match,
        "pass": passed,
        "disposition": disposition,
        "claim_boundary": CLAIM_BOUNDARY,
        "supervision_scope": SUPERVISION_SCOPE,
        "f18_ledger": "do not rewrite F-18 as a pass",
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "26_simulation_only_3d_close.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    lines = [
        "# Experiment 26 — simulation-only 3D close of F-18",
        "",
        f"Overall: **{'PASS' if passed else 'FAIL'}**",
        "",
        f"Mean final worst q: `{report['mean_final_worst_q']:.6f}`; "
        f"minimum: `{report['minimum_final_worst_q']:.6f}`; "
        f"CV: `{report['final_worst_q_cv']:.6f}`.",
        "",
        f"F-18 rectangle gates G-26-2..5: "
        f"{'closed' if rectangle_closed else 'not closed'}.",
        f"G-26-6 population-bar match: "
        f"{'yes' if population_bar_match else 'no'}.",
        "",
        f"Claim boundary: {CLAIM_BOUNDARY}",
        "",
        "Successor to F-18; does not rewrite F-18.",
        "",
    ]
    (RESULTS / "26_report.md").write_text("\n".join(lines))
    print(json.dumps(report, indent=2))
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--aggregate", action="store_true")
    args = parser.parse_args()
    try:
        require_signoff()
    except UnsignedProtocolError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    if args.aggregate:
        return 0 if aggregate()["pass"] else 1
    if args.seed is None:
        parser.error("provide --seed or --aggregate")
    run_seed(args.seed, args.force)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
