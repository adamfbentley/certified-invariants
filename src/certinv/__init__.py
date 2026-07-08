"""certinv — certified representation learning in exactly solvable testbeds.

Port status (see docs/LINEAGE.md): all functionality currently lives in
legacy/ as verbatim, provenance-frozen copies from universality-discovery.
Modules here are ported incrementally, each port gated by the corresponding
test in tests/. DO NOT import from legacy/ in new experiment code except
through the shims in this package, so the port boundary stays visible.
"""

__version__ = "0.0.1"
