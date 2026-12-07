"""Unified PuLP 3.x / 4.x MILP backend preferring in-process HiGHS."""
from __future__ import annotations

from typing import Any, Optional

import pulp
from pulp import LpBinary, LpContinuous, LpProblem

_SOLVER_CACHE: Optional[str] = None


def add_binary_var(prob: LpProblem, name: str) -> Any:
    """Create a binary decision variable cleanly across PuLP 3.x and 4.x."""
    if hasattr(prob, "add_variable"):
        return prob.add_variable(name, lowBound=0, upBound=1, cat=LpBinary)
    return pulp.LpVariable(name, lowBound=0, upBound=1, cat=LpBinary)


def add_continuous_unit_var(prob: LpProblem, name: str) -> Any:
    """Create a [0, 1] continuous variable (e.g. for totally unimodular slot matching)."""
    if hasattr(prob, "add_variable"):
        return prob.add_variable(name, lowBound=0, upBound=1, cat=LpContinuous)
    return pulp.LpVariable(name, lowBound=0, upBound=1, cat=LpContinuous)


def is_optimal_status(solve_result: Any) -> bool:
    """Return True if a PuLP 3.x int status or PuLP 4.x LpSolveStats is Optimal."""
    if hasattr(solve_result, "status"):
        status = solve_result.status
        if hasattr(pulp, "LpSolveStatus"):
            return status == pulp.LpSolveStatus.Optimal
        return int(status) == 1
    if hasattr(pulp, "LpStatusOptimal"):
        return solve_result == pulp.LpStatusOptimal
    return int(solve_result) == 1


def var_is_selected(var: Any) -> bool:
    """Safely check whether a binary LpVariable was chosen (handles float tolerance)."""
    val = getattr(var, "varValue", None)
    if val is None and hasattr(var, "value"):
        val = var.value()
    try:
        return float(val) > 0.5
    except (TypeError, ValueError):
        return False


def active_solver_name() -> str:
    """Return the preferred available MILP solver identifier."""
    global _SOLVER_CACHE
    if _SOLVER_CACHE is not None:
        return _SOLVER_CACHE

    available = set(pulp.listSolvers(onlyAvailable=True))
    for candidate in ("HiGHS", "HiGHS_CMD", "COIN_CMD", "PULP_CBC_CMD"):
        if candidate in available and hasattr(pulp, candidate):
            _SOLVER_CACHE = candidate
            return candidate

    # Last resort: try instantiating HiGHS or CBC directly
    for candidate in ("HiGHS", "HiGHS_CMD", "COIN_CMD", "PULP_CBC_CMD"):
        cls = getattr(pulp, candidate, None)
        if cls is not None:
            try:
                inst = cls(msg=False)
                if inst.available():
                    _SOLVER_CACHE = candidate
                    return candidate
            except Exception:
                continue

    raise RuntimeError(
        "No supported MILP solver found (install `highspy` for HiGHS or CBC for COIN_CMD)."
    )


def get_milp_solver(
    *,
    time_limit: Optional[int] = None,
    msg: bool = False,
    threads: Optional[int] = None,
    prefer: Optional[str] = None,
) -> Any:
    """Instantiate the active MILP solver (in-process HiGHS by default, CBC fallback)."""
    name = prefer or active_solver_name()
    cls = getattr(pulp, name, None)
    if cls is None:
        name = active_solver_name()
        cls = getattr(pulp, name)

    kwargs: dict[str, Any] = {"msg": msg}
    if time_limit is not None:
        kwargs["timeLimit"] = max(1, int(time_limit))
    if threads is not None:
        req_threads = max(1, int(threads))
        kwargs["threads"] = req_threads
        if name == "HiGHS":
            try:
                import highspy

                cur_threads = int(highspy.Highs.getThreadSchedulerNumThreads())
                if cur_threads > 0 and cur_threads != req_threads:
                    highspy.Highs.resetGlobalScheduler(True)
            except Exception:
                pass

    try:
        return cls(**kwargs)
    except TypeError:
        # Some fallback wrappers do not accept `threads`
        kwargs.pop("threads", None)
        return cls(**kwargs)


__all__ = [
    "active_solver_name",
    "add_binary_var",
    "add_continuous_unit_var",
    "get_milp_solver",
    "is_optimal_status",
    "var_is_selected",
]
