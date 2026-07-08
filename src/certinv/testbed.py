"""Fractional-EW Gaussian field testbed — exact sampling + analytic ground truth.

PORT STATUS: shim. Wraps legacy/testbed_source.py verbatim until each
function is ported with its gate (tests/test_gates.py). The legacy module's
own docstring documents the (empirically pinned) normalization conventions —
read it before touching anything: the L-factor in the mode variance and the
dropped DC/Nyquist modes are NOT free choices.

Target public API for the port (keep names stable for experiments/):
    sample_fields(alpha, nu2, omega_tilde, L, n, seed) -> (n, L) array
    exact_W2(alpha, nu2, omega_tilde, L) -> float
    fisher_information_alpha(alpha, nu2, omega_tilde, L) -> float   # raw-field ceiling
    kl_divergence(params1, params2, L) -> float
    summary_ladder(fields, Ls) -> log W_sat ladder                  # Level-0 observable
    nu2_from_u(u, alpha, omega_tilde, L_min) -> float               # amplitude convention
"""

import importlib.util
import pathlib
import sys

_LEGACY = pathlib.Path(__file__).resolve().parents[2] / "legacy" / "testbed_source.py"


def load_legacy():
    """Load the frozen parent-project testbed module.

    Note: the legacy file is an experiment script; importing it may expose
    experiment entry points as well as the library functions. Use only the
    functions named in this module's docstring; everything else is
    off-limits to new code.
    """
    spec = importlib.util.spec_from_file_location("certinv_legacy_testbed", _LEGACY)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["certinv_legacy_testbed"] = mod
    spec.loader.exec_module(mod)
    return mod
