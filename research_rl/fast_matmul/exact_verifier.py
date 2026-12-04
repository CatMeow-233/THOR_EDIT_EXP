"""Independent sparse tensor identity and execution checks over F2, Z and Q."""

from fractions import Fraction
from itertools import product
from numbers import Integral
from operator import add, xor
import math
import random
import re


_FACTOR_NAMES = ("U", "V", "W")
_RATIONAL = re.compile(r"(0|-?[1-9][0-9]*)/([1-9][0-9]*)")
_MISMATCH_LIMIT = 8


def _coefficient(value, field):
    if type(value) is int:
        return value
    if field in ("Z", "Q") and type(value) is str:
        match = _RATIONAL.fullmatch(value)
        if match:
            numerator, denominator = map(int, match.groups())
            if denominator == 1:
                return numerator
            if field == "Q":
                fraction = Fraction(numerator, denominator)
                if fraction.denominator == denominator:
                    return fraction
    raise ValueError(f"invalid exact coefficient for {field}")


def _json_exact(value):
    if isinstance(value, Fraction):
        if value.denominator != 1:
            return f"{value.numerator}/{value.denominator}"
        return value.numerator
    return value


def _prepare(candidate):
    if not isinstance(candidate, dict):
        raise ValueError("candidate must be a dictionary")
    shape, field = candidate.get("shape"), candidate.get("field")
    if not isinstance(shape, (list, tuple)) or len(shape) != 3:
        raise ValueError("shape must contain m, n, p")
    if any(type(size) is not int or size < 1 for size in shape):
        raise ValueError("shape dimensions must be positive Python integers")
    if type(field) is not str or field not in ("F2", "Z", "Q"):
        raise ValueError("field must be F2, Z, or Q")
    m, n, p = shape
    factors = []
    for name, width in zip(_FACTOR_NAMES, (m * n, n * p, m * p)):
        rows = candidate.get(name)
        if not isinstance(rows, (list, tuple)):
            raise ValueError(f"{name} must be a sequence of coefficient rows")
        sparse_rows = []
        for term_index, row in enumerate(rows):
            if not isinstance(row, (list, tuple)) or len(row) != width:
                raise ValueError(f"{name}[{term_index}] must have width {width}")
            sparse = []
            for index, value in enumerate(row):
                try:
                    coefficient = _coefficient(value, field)
                except ValueError as exc:
                    raise ValueError(f"{name}[{term_index}][{index}]: {exc}") from exc
                if coefficient:
                    sparse.append((index, coefficient))
            sparse_rows.append(sparse)
        factors.append(sparse_rows)
    if len({len(rows) for rows in factors}) != 1:
        raise ValueError("U, V and W must have equal term counts")
    return (m, n, p), field, list(zip(*factors))


def _term_measurements(terms, field):
    zero_terms = []
    max_coefficient = 0
    noncanonical_bits = False
    for index, term in enumerate(terms):
        if not all(term) or (
            field == "F2" and any(not any(value % 2 for _, value in row) for row in term)
        ):
            zero_terms.append(index)
        for row in term:
            for _, value in row:
                max_coefficient = max(max_coefficient, abs(value))
                if field == "F2" and value != 1:
                    noncanonical_bits = True
    return zero_terms, max_coefficient, noncanonical_bits


def _target_entries(shape):
    m, n, p = shape
    return {
        (a, (a % n) * p + column, (a // n) * p + column)
        for a in range(m * n)
        for column in range(p)
    }


def _exact_tensor_error(shape, field, terms):
    expected_entries = _target_entries(shape)
    residual = dict.fromkeys(expected_entries, 1 if field == "F2" else -1)
    for u, v, w in terms:
        for (a, x), (b, y), (c, z) in product(u, v, w):
            point = (a, b, c)
            value = residual.get(point, 0) + x * y * z
            if field == "F2":
                value %= 2
            if value:
                residual[point] = value
            elif point in residual:
                del residual[point]
    examples = []
    for point in sorted(residual)[:_MISMATCH_LIMIT]:
        expected = int(point in expected_entries)
        difference = residual[point]
        actual = expected + difference
        if field == "F2":
            actual %= 2
        examples.append({
            "index": list(point),
            "expected": expected,
            "actual": _json_exact(actual),
            "residual": _json_exact(difference),
        })
    return {
        "total_entries": math.prod(shape) ** 2,
        "mismatch_count": len(residual),
        "max_abs_error": _json_exact(max(map(abs, residual.values()), default=0)),
        "examples": examples,
    }


def verify_exact(candidate, *, coefficient_cap=1000):
    """Compare every tensor coefficient exactly and report the active rank."""
    report = {
        "pass": False,
        "rank": None,
        "term_count": None,
        "max_coefficient": None,
        "zero_product_terms": None,
        "tensor_error": None,
        "errors": [],
    }
    if type(coefficient_cap) is not int or coefficient_cap < 0:
        report["errors"].append("coefficient_cap must be a nonnegative Python integer")
        return report
    try:
        shape, field, terms = _prepare(candidate)
    except ValueError as exc:
        report["errors"].append(str(exc))
        return report
    zero_terms, max_coefficient, noncanonical_bits = _term_measurements(terms, field)
    report.update({
        "rank": len(terms) - len(zero_terms),
        "term_count": len(terms),
        "max_coefficient": _json_exact(max_coefficient),
        "zero_product_terms": zero_terms,
    })
    if max_coefficient > coefficient_cap:
        report["errors"].append("coefficient exceeds coefficient_cap")
    if noncanonical_bits:
        report["errors"].append("F2 coefficients must be canonical bits")
    if zero_terms:
        report["errors"].append("zero-product terms are not allowed")
    if noncanonical_bits:
        return report

    tensor_error = _exact_tensor_error(shape, field, terms)
    report["tensor_error"] = tensor_error
    if tensor_error["mismatch_count"]:
        report["errors"].append("exact tensor identity failed")
    report["pass"] = not report["errors"]
    return report


def verify_naive_start(candidate):
    """Require the full set of positive unit triplets, in any term order."""
    report = {"pass": False, "rank": None, "expected_rank": None, "errors": []}
    try:
        shape, field, terms = _prepare(candidate)
    except ValueError as exc:
        report["errors"].append(str(exc))
        return report
    report["rank"] = len(terms) - len(_term_measurements(terms, field)[0])
    expected = _target_entries(shape)
    report["expected_rank"] = len(expected)
    if len(terms) != len(expected):
        report["errors"].append("naive start must contain m*n*p terms")
    triplets = set()
    for term in terms:
        if any(len(row) != 1 or row[0][1] != 1 for row in term):
            report["errors"].append("naive start requires positive unit vectors")
            return report
        triplets.add(tuple(row[0][0] for row in term))
    if triplets != expected or len(triplets) != len(terms):
        report["errors"].append("naive start must include each (i,k,j) triplet once")
    report["pass"] = not report["errors"]
    return report


def _exact_input(matrix, rows, columns, field):
    try:
        correct_size = len(matrix) == rows and all(len(row) == columns for row in matrix)
    except TypeError as exc:
        raise ValueError("input must be a two-dimensional matrix") from exc
    if not correct_size:
        raise ValueError(f"input must have shape ({rows}, {columns})")
    values = []
    for row in matrix:
        for value in row:
            if isinstance(value, Integral):
                values.append(int(value) % 2 if field == "F2" else int(value))
            elif field != "F2" and isinstance(value, Fraction):
                values.append(value)
            elif field != "F2" and type(value) is str:
                values.append(_coefficient(value, "Q"))
            else:
                raise ValueError("matrix operand must be exact in the execution field")
    return values


def _sum_terms(values, combine):
    values = iter(values)
    total = next(values, 0)
    for value in values:
        total = combine(total, value)
    return total


def _scale(value, coefficient):
    if coefficient == 1:
        return value
    if coefficient == -1:
        return -value
    return coefficient * value


def _run_terms(terms, left, right, output_width, *, binary):
    combine = xor if binary else add
    outputs = [[] for _ in range(output_width)]
    for u, v, w in terms:
        a = _sum_terms((_scale(left[index], coeff) for index, coeff in u), combine)
        b = _sum_terms((_scale(right[index], coeff) for index, coeff in v), combine)
        value = a & b if binary else a * b
        for index, coeff in w:
            outputs[index].append(_scale(value, coeff))
    return [_sum_terms(values, combine) for values in outputs]


def execute_exact(candidate, A, B):
    """Execute the bilinear terms and return a nested matrix of exact scalars.

    Integer coefficients also act on exact rational inputs. F2 accepts
    integer inputs and interprets their residues in F2.
    """
    (m, n, p), field, terms = _prepare(candidate)
    binary = field == "F2"
    if binary and _term_measurements(terms, field)[2]:
        raise ValueError("F2 coefficients must be canonical bits")
    left = _exact_input(A, m, n, field)
    right = _exact_input(B, n, p, field)
    flat = _run_terms(terms, left, right, m * p, binary=binary)
    return [flat[start:start + p] for start in range(0, m * p, p)]


def _operation_counts(terms, output_width):
    left_additions, right_additions = 0, 0
    output_terms = [0] * output_width
    scalar_multiplies, scalar_negations = 0, 0
    for u, v, w in terms:
        left_additions += max(0, len(u) - 1)
        right_additions += max(0, len(v) - 1)
        for index, _ in w:
            output_terms[index] += 1
        for row in (u, v, w):
            for _, coefficient in row:
                scalar_multiplies += abs(coefficient) != 1
                scalar_negations += coefficient == -1
    output_additions = sum(max(0, count - 1) for count in output_terms)
    return {
        "u_additions": left_additions,
        "v_additions": right_additions,
        "w_additions": output_additions,
        "total_additions": left_additions + right_additions + output_additions,
        "bilinear_multiplications": len(terms),
        "scalar_coefficient_multiplications": scalar_multiplies,
        "scalar_coefficient_negations": scalar_negations,
    }


def _oracle(A, B, shape, domain):
    m, n, p = shape
    sums = []
    for i in range(m):
        row = []
        for j in range(p):
            if domain == "F2":
                value = 0
                for k in range(n):
                    value ^= A[i][k] & B[k][j]
            elif domain == "FP64":
                value = math.fsum(A[i][k] * B[k][j] for k in range(n))
            else:
                value = sum(A[i][k] * B[k][j] for k in range(n))
            row.append(value)
        sums.append(row)
    return sums


def _audit_exact_trials(candidate, shape, field, rng, trial_count):
    m, n, p = shape
    binary = field == "F2"

    def sample():
        if binary:
            return rng.getrandbits(1)
        denominator = rng.choice((2, 3, 5, 7, 11))
        quotient = rng.randint(-4, 3)
        numerator = quotient * denominator + rng.randrange(1, denominator)
        return Fraction(numerator, denominator)

    mismatch_trials = 0
    first_mismatch = None
    for trial in range(trial_count):
        A = [[sample() for _ in range(n)] for _ in range(m)]
        B = [[sample() for _ in range(p)] for _ in range(n)]
        actual = execute_exact(candidate, A, B)
        expected = _oracle(A, B, shape, field)
        if actual != expected:
            mismatch_trials += 1
            if first_mismatch is None:
                for i, j in product(range(m), range(p)):
                    if actual[i][j] != expected[i][j]:
                        first_mismatch = {
                            "trial": trial, "index": [i, j],
                            "actual": _json_exact(actual[i][j]),
                            "expected": _json_exact(expected[i][j]),
                        }
                        break
    return {
        "pass": mismatch_trials == 0,
        "field": "F2" if binary else "Q",
        "trial_count": trial_count,
        "mismatch_trials": mismatch_trials,
        "first_mismatch": first_mismatch,
    }


def _real_inputs(shape, scenario, rng):
    m, n, p = shape
    A = [[rng.gauss(0.0, 1.0) for _ in range(n)] for _ in range(m)]
    B = [[rng.gauss(0.0, 1.0) for _ in range(p)] for _ in range(n)]
    scale_a, scale_b = 1.0, 1.0
    if scenario != "random":
        scale_a, scale_b = 10.0 ** rng.uniform(-12, 12), 10.0 ** rng.uniform(-12, 12)
    if scenario == "ill_conditioned":
        if n >= 2:
            # Matched inner products nearly cancel in every output entry.
            for row in A:
                row[1] = row[0]
            for j in range(p):
                B[1][j] = -B[0][j] * (1.0 + rng.uniform(-1e-12, 1e-12))
            for k in range(2, n):
                B[k] = [value * 1e-12 for value in B[k]]
        # Also vary the magnitudes across output rows and columns.
        for i in range(m):
            A[i] = [value * 10.0 ** (-8 * i / max(1, m - 1)) for value in A[i]]
        for j in range(p):
            column_scale = 10.0 ** (-8 * j / max(1, p - 1))
            for row in B:
                row[j] *= column_scale
    return (
        [[value * scale_a for value in row] for row in A],
        [[value * scale_b for value in row] for row in B],
        scale_a, scale_b,
    )


def _fp64_stats():
    return {
        "trial_count": 0,
        "nonfinite_trials": 0,
        "max_absolute_error": 0.0,
        "max_normalized_error": 0.0,
        "max_output_relative_error": None,
        "input_scale_a_range": None,
        "input_scale_b_range": None,
    }


def _record_fp64_trial(stats, scale_a, scale_b, errors):
    stats["trial_count"] += 1
    for name, scale in (("input_scale_a_range", scale_a), ("input_scale_b_range", scale_b)):
        prior = stats[name] or [scale, scale]
        stats[name] = [min(prior[0], scale), max(prior[1], scale)]
    if errors is None:
        stats["nonfinite_trials"] += 1
        return
    for key, value in errors.items():
        prior = stats[key]
        if value is not None and (prior is None or value > prior):
            stats[key] = value


def _audit_fp64_trials(terms, shape, rng, trial_count):
    m, n, p = shape
    float_terms = [
        tuple([(index, float(value)) for index, value in row] for row in term)
        for term in terms
    ]
    scenarios = {name: _fp64_stats() for name in ("random", "scaled", "ill_conditioned")}
    scenario_names = tuple(scenarios)
    overall = _fp64_stats()
    for trial in range(trial_count):
        scenario = scenario_names[trial % len(scenario_names)]
        A, B, scale_a, scale_b = _real_inputs(shape, scenario, rng)
        actual = _run_terms(
            float_terms, [value for row in A for value in row],
            [value for row in B for value in row], m * p, binary=False,
        )
        expected = [value for row in _oracle(A, B, shape, "FP64") for value in row]
        error = max(abs(a - b) for a, b in zip(actual, expected))
        input_norms = max(sum(map(abs, row)) for row in A) * max(sum(map(abs, row)) for row in B)
        output_norm = max(map(abs, expected))
        errors = {
            "max_absolute_error": error,
            "max_normalized_error": error / input_norms if input_norms else error,
            "max_output_relative_error": error / output_norm if output_norm else None,
        }
        if (
            not all(map(math.isfinite, actual))
            or any(value is not None and not math.isfinite(value) for value in errors.values())
        ):
            errors = None
        _record_fp64_trial(overall, scale_a, scale_b, errors)
        _record_fp64_trial(scenarios[scenario], scale_a, scale_b, errors)
    return {
        "pass": overall["nonfinite_trials"] == 0,
        "pass_criterion": "finite outputs and error metrics",
        "normalized_error_denominator": "induced infinity norm of A times that of B",
        "output_relative_error_denominator": "max absolute reference output entry",
        "ill_conditioned_input": "inner-product cancellation and row/column scaling"
        if n >= 2 else "row/column scaling with n=1",
        "scenarios": scenarios,
        **overall,
    }


def audit_execution(candidate, seed, trial_count=1000, *, include_cross_field_fp64=False):
    """Check exact execution and measure FP64 error for real candidates.

    Opting in also measures an exact F2 candidate's literal binary factors
    as real coefficients. This diagnostic leaves the F2 gate unchanged.
    """
    if type(trial_count) is not int or trial_count < 1:
        raise ValueError("trial_count must be a positive Python integer")
    verifier = verify_exact(candidate)
    report = {
        "pass": False,
        "field": None,
        "trial_count": trial_count,
        "exact_verification": verifier,
        "operation_counts": None,
        "exact_trials": None,
        "fp64": None,
    }
    if include_cross_field_fp64:
        report["cross_field_fp64"] = None
    if verifier["tensor_error"] is None or "coefficient exceeds coefficient_cap" in verifier["errors"]:
        return report
    shape, field, terms = _prepare(candidate)
    m, _, p = shape
    rng = random.Random(seed)
    binary = field == "F2"
    exact = _audit_exact_trials(candidate, shape, field, rng, trial_count if binary else min(trial_count, 32))
    fp64 = None if binary else _audit_fp64_trials(terms, shape, rng, trial_count)
    report.update({
        "field": field,
        "operation_counts": _operation_counts(terms, m * p),
        "exact_trials": exact,
        "fp64": fp64,
        "pass": verifier["pass"] and exact["pass"] and (fp64 is None or fp64["pass"]),
    })
    if include_cross_field_fp64 and binary and verifier["pass"]:
        diagnostic = _audit_fp64_trials(terms, shape, random.Random(seed), trial_count)
        diagnostic["finite"] = diagnostic.pop("pass")
        del diagnostic["pass_criterion"]
        diagnostic.update({
            "source_field": "F2",
            "evaluation_field": "R",
            "precision": "FP64",
            "embedding": "literal 0/1 coefficients",
            "reference": "standard real matrix multiplication",
            "diagnostic_only": True,
            "real_identity_certified": False,
            "affects_pass": False,
        })
        report["cross_field_fp64"] = diagnostic
    return report
