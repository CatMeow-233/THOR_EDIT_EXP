"""Budgeted integer lifting from exact binary decompositions."""

from collections import defaultdict
from itertools import product
import math
import random
from time import perf_counter

from .exact_verifier import _prepare, verify_exact


class _TimeLimit(Exception):
    pass


def _check_time(deadline):
    if perf_counter() >= deadline:
        raise _TimeLimit


def _mod4_system(shape, terms, deadline):
    """Build J(x)d = (T - F(x))/2 over F2 for binary x."""
    m, n, p = shape
    widths = (m * n, n * p, m * p)
    stride = sum(widths)
    residual = defaultdict(int)
    for i in range(m):
        _check_time(deadline)
        for k in range(n):
            for j in range(p):
                residual[i * n + k, k * p + j, i * p + j] = 1
    rows = defaultdict(int)
    odd_mask = 0
    for term_index, term in enumerate(terms):
        _check_time(deadline)
        a, b, c = [[index for index, _ in factor] for factor in term]
        offsets = (term_index * stride, term_index * stride + widths[0],
                   term_index * stride + widths[0] + widths[1])
        for indices, offset in zip((a, b, c), offsets):
            for index in indices:
                odd_mask |= 1 << (offset + index)
        for point in product(a, b, c):
            residual[point] -= 1
        for i in range(widths[0]):
            mask = 1 << (offsets[0] + i)
            for j, k in product(b, c):
                rows[i, j, k] ^= mask
        for j in range(widths[1]):
            mask = 1 << (offsets[1] + j)
            for i, k in product(a, c):
                rows[i, j, k] ^= mask
        for k in range(widths[2]):
            mask = 1 << (offsets[2] + k)
            for i, j in product(a, b):
                rows[i, j, k] ^= mask
    # F2 verification guarantees that all entries of the residual are even.
    equations = [(mask, (residual.get(point, 0) // 2) % 2) for point, mask in rows.items()]
    equations.extend(
        (0, (value // 2) % 2) for point, value in residual.items() if point not in rows
    )
    return equations, odd_mask, len(terms) * stride


def _solve_mod4(equations, variable_mask, deadline):
    pivots = {}
    for mask, rhs in equations:
        _check_time(deadline)
        mask &= variable_mask
        while mask:
            index = mask.bit_length() - 1
            prior = pivots.get(index)
            if prior is None:
                pivots[index] = (mask, rhs)
                break
            mask ^= prior[0]
            rhs ^= prior[1]
        else:
            if rhs:
                return None, []
    free = [
        index for index in range(variable_mask.bit_length())
        if (variable_mask >> index) & 1 and index not in pivots
    ]
    return sorted(pivots.items()), free


def _mod4_solutions(pivots, free, rng):
    # An odd stride permutes all free assignments, starting with all zeroes.
    space_size = 1 << len(free)
    stride = rng.getrandbits(len(free)) | 1
    for attempt in range(space_size):
        assignment = (attempt * stride) % space_size
        correction = 0
        for index in free:
            correction |= (assignment & 1) << index
            assignment >>= 1
        for index, (mask, rhs) in pivots:
            if ((correction & mask).bit_count() & 1) != rhs:
                correction |= 1 << index
        yield correction


def _representative(candidate, correction, negative_even):
    lifted = {"shape": list(candidate["shape"]), "field": "Z"}
    lifted.update((name, []) for name in ("U", "V", "W"))
    index = 0
    for term in zip(candidate["U"], candidate["V"], candidate["W"]):
        for name, row in zip(("U", "V", "W"), term):
            new_row = []
            for value in row:
                if (correction >> index) & 1:
                    value = -1 if value else (-2 if (negative_even >> index) & 1 else 2)
                new_row.append(value)
                index += 1
            lifted[name].append(new_row)
    return lifted


def _submask(value, indices):
    mask = 0
    for index in indices:
        mask |= (value & 1) << index
        value >>= 1
    return mask


def _support_report(variables):
    return {
        "variables": variables,
        "mod4_feasible": None,
        "linear_rank": None,
        "nullity": None,
        "attempted": 0,
    }


def _search_mode(candidate, equations, variables, odd_mask, budget, deadline, rng, report, mode, seen):
    profile = report["support"][mode]
    pivots, free = _solve_mod4(equations, variables, deadline)
    profile["mod4_feasible"] = pivots is not None
    if pivots is None:
        report["failures"][f"{mode}_mod4_inconsistent"] += 1
        return
    profile.update({"linear_rank": len(pivots), "nullity": len(free)})
    if budget <= 0:
        return

    def try_representative(correction, negative_even):
        _check_time(deadline)
        key = (correction, negative_even)
        if key in seen:
            return False
        seen.add(key)
        report["attempted"] += 1
        profile["attempted"] += 1
        lifted = _representative(candidate, correction, negative_even)
        verification = verify_exact(lifted)
        report["last_exact_verification"] = verification
        _check_time(deadline)
        if verification["pass"]:
            report["algorithm"] = lifted
            report["exact_verification"] = verification
            report["support"]["winner"] = mode
            report["support"]["winner_added_nonzero_coefficients"] = (
                correction & ~odd_mask
            ).bit_count()
        else:
            report["failures"]["exact_verification"] += 1
        return True

    # Try the affine mod-4 solutions first. Keep their sign degrees of freedom
    # for subsequent exact trials when the affine solution space is exhausted.
    even_options = []
    for correction in _mod4_solutions(pivots, free, rng):
        _check_time(deadline)
        even_bits = correction & ~odd_mask
        negative_even = 0
        if even_bits and profile["attempted"]:
            negative_even = rng.getrandbits(even_bits.bit_length()) & even_bits
        if try_representative(correction, negative_even):
            budget -= 1
        if report["algorithm"] is not None or budget == 0:
            return
        if even_bits:
            indices = [index for index in range(even_bits.bit_length()) if (even_bits >> index) & 1]
            even_options.append((correction, indices))
    for correction, indices in even_options:
        count = 1 << len(indices)
        stride = rng.getrandbits(len(indices)) | 1
        for attempt in range(count):
            mask = _submask((attempt * stride) % count, indices)
            if try_representative(correction, mask):
                budget -= 1
            if report["algorithm"] is not None or budget == 0:
                return


def lift_mod2(candidate, *, seed, budget_steps, time_limit_s):
    """Search signed integer representatives and independently verify over Z.

    First restrict odd slots to ±1 and zero slots to 0. If that fails,
    allow even coefficients ±2 in zero slots. Both spaces satisfy exact
    first-order mod-4 equations before any full integer verification.
    """
    if type(budget_steps) is not int or budget_steps < 0:
        raise ValueError("budget_steps must be a nonnegative Python integer")
    if type(time_limit_s) not in (int, float) or not math.isfinite(time_limit_s) or time_limit_s < 0:
        raise ValueError("time_limit_s must be finite and nonnegative")
    start = perf_counter()
    deadline = start + time_limit_s
    report = {
        "pass": False,
        "algorithm": None,
        "attempted": 0,
        "elapsed_s": None,
        "budget_steps": budget_steps,
        "time_limit_s": time_limit_s,
        "termination": None,
        "method": "exact first-order mod4 Hensel, followed by exact Z tensor verification",
        "failures": {
            "invalid_f2": 0,
            "fixed_mod4_inconsistent": 0,
            "expanded_mod4_inconsistent": 0,
            "exact_verification": 0,
        },
        "f2_verification": None,
        "exact_verification": None,
        "last_exact_verification": None,
        "support": None,
        "fractional_hint": None,
    }
    try:
        _check_time(deadline)
        if budget_steps == 0:
            report["termination"] = "budget_exhausted"
            return report
        field = candidate.get("field") if isinstance(candidate, dict) else None
        if type(field) is not str or field != "F2":
            report["failures"]["invalid_f2"] += 1
            report["termination"] = "invalid_f2_candidate"
            return report
        f2_verification = verify_exact(candidate)
        report["f2_verification"] = f2_verification
        _check_time(deadline)
        if not f2_verification["pass"]:
            report["failures"]["invalid_f2"] += 1
            report["termination"] = "invalid_f2_candidate"
            return report
        shape, _, terms = _prepare(candidate)
        equations, odd_mask, variable_count = _mod4_system(shape, terms, deadline)
        odd_count = odd_mask.bit_count()
        report["support"] = {
            "original_nonzero_coefficients": odd_count,
            "original_zero_slots": variable_count - odd_count,
            "mod4_equation_count": len(equations),
            "fixed": _support_report(odd_count),
            "expanded": _support_report(variable_count),
            "winner": None,
            "winner_added_nonzero_coefficients": None,
        }
        rng, seen = random.Random(seed), set()
        can_expand = odd_count < variable_count
        fixed_budget = max(1, budget_steps // 2) if can_expand else budget_steps
        _search_mode(candidate, equations, odd_mask, odd_mask, fixed_budget, deadline, rng, report, "fixed", seen)
        if report["algorithm"] is None and can_expand:
            _search_mode(
                candidate, equations, (1 << variable_count) - 1, odd_mask,
                budget_steps - report["attempted"], deadline, rng, report, "expanded", seen,
            )
        if report["algorithm"] is not None:
            report["pass"] = True
            report["termination"] = "exact_z_solution"
        elif report["attempted"] >= budget_steps:
            report["termination"] = "budget_exhausted"
        else:
            report["termination"] = "representatives_exhausted"
    except _TimeLimit:
        report["termination"] = "time_limit"
    finally:
        report["elapsed_s"] = perf_counter() - start
    return report
