"""Phase-1 comparison cohort (contract F6): versioned, fail-closed comparability.

A cohort declares which axes runs MAY deviate on (``allowed_axes``) and which
conditions are held constant (``fixed``). Any undeclared deviation between
runs, or any violation of a fixed condition, rejects the whole comparison.
Existing fail-closed checks are not loosened by this module.
"""


class CohortError(ValueError):
    """A run violates the cohort contract (undeclared axis or fixed-condition breach)."""


def _varying_fields(runs: list) -> set:
    """Fields with more than one distinct value among the runs that carry them."""
    union = set()
    for run in runs:
        union.update(run.keys())
    varying = set()
    for field in union:
        seen = {run[field] for run in runs if field in run}
        if len(seen) > 1:
            varying.add(field)
    return varying


def validate_comparison(cohort: dict, runs: list) -> bool:
    """Return True iff every run is admissible under the cohort; else raise.

    * A field whose value varies across runs must be declared in
      ``cohort['allowed_axes']`` — otherwise the deviation is undeclared and
      the comparison fails closed (CohortError).
    * A field in ``cohort['fixed']`` present in a run must equal the fixed
      value there. Runs may OMIT fixed fields entirely (they are cohort-level
      constants carried elsewhere, not per-run facts); omission is not a
      deviation.
    """
    if not isinstance(cohort, dict):
        raise ValueError("cohort: expected a dict")
    if not isinstance(runs, (tuple, list)):
        raise ValueError("runs: expected a tuple or list")
    for run in runs:
        if not isinstance(run, dict):
            raise ValueError("runs: expected dicts")
    allowed_axes = tuple(cohort.get("allowed_axes", ()))
    fixed = cohort.get("fixed", {})
    for field in _varying_fields(list(runs)):
        if field not in allowed_axes:
            raise CohortError(f"undeclared deviation on axis {field!r}")
    for field, expected in fixed.items():
        for i, run in enumerate(runs):
            if field in run and run[field] != expected:
                raise CohortError(
                    f"run {i} violates fixed condition {field!r}: "
                    f"expected {expected!r}, got {run[field]!r}"
                )
    return True
