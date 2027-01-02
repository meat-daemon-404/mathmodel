"""Modelling toolset the agent imports inside run_python.

Kept dependency-light: everything degrades to stdlib if scipy/pulp are absent,
because a competition machine frequently will not have them and "pip install"
mid-task is a network gamble.
"""

from __future__ import annotations

import json
import math
import os
import statistics
import sys
from itertools import islice
from numbers import Integral, Real


# ---------------- linear / integer programming ----------------

def _clean(v, digits=10):
    """Solver output is float64 and carries ~1e-14 residuals.

    Both leak into the report if passed through: numpy scalars serialise to
    strings under json.dump(default=str), and 4.999999999999943 reads as a
    different number than 5. Flatten to python floats and snap genuine
    round-numbers, without touching values that really are 4.9999.
    """
    if isinstance(v, bool):
        return v
    try:
        f = float(v)
    except (TypeError, ValueError):
        return v
    if math.isnan(f) or math.isinf(f):
        return f
    r = round(f, digits)
    if r != f and abs(f - round(f)) < 1e-9 * max(1.0, abs(f)):
        return float(round(f))
    return r


def _scrub(obj):
    if isinstance(obj, dict):
        return {k: _scrub(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_scrub(v) for v in obj]
    return _clean(obj) if isinstance(obj, (int, float)) and not isinstance(obj, bool) else obj


def solve_lp(c, A=None, b=None, Aeq=None, beq=None, bounds=None, integrality=None):
    """max or min a linear objective under linear constraints.

    Signature follows scipy (it MINIMISES). To MAXIMISE profit, pass the
    original profit coefficients to ``solve_lp_max``. Only continuous LPs
    report marginals: integer optima have no ordinary LP shadow prices.
    Without scipy, support only small, explicitly bounded all-integer boxes
    and standard-form continuous LPs; never silently relax a constraint.
    """
    n = len(c)
    if integrality is None:
        modes = [0] * n
    else:
        try:
            modes = list(integrality)
        except TypeError:
            modes = [integrality]
        if len(modes) == 1:
            modes *= n
        if len(modes) != n or any(v not in (0, 1, 2, 3) for v in modes):
            return {"ok": False, "why": "invalid integrality codes or length"}
    discrete = any(modes)
    # Mirror scipy's single bound pair / per-variable pairs convention.
    bounds = [(0, None)] if bounds is None else list(bounds)
    if len(bounds) == 2 and not hasattr(bounds[0], "__iter__"):
        bounds = [bounds]
    if len(bounds) == 1:
        bounds *= n
    if len(bounds) != n or any(not hasattr(pair, "__len__") or len(pair) != 2 for pair in bounds):
        return {"ok": False, "why": "expected one bound pair per variable"}

    # Tighten finite bounds before presolve. Some versions of HiGHS can
    # report a fractional *or suboptimal* solution with fractional bounds
    # on integer columns. Continuous columns must keep their exact bounds.
    solver_modes = modes.copy()
    signs = [1] * n
    for i, mode in enumerate(modes):
        if mode == 0:
            continue
        lo, hi = bounds[i]
        if mode in (1, 3):
            if lo is not None and math.isfinite(lo):
                lo = math.ceil(lo)
            if hi is not None and math.isfinite(hi):
                hi = math.floor(hi)
        if lo is not None and hi is not None and lo > hi:
            if mode == 1:
                return {"ok": False, "why": f"var {i} has no integer in its bounds"}
            lo = hi = 0  # Empty active interval: a semi-variable can still be zero.
        if mode in (2, 3):
            # Domain = {0} union the active interval. HiGHS requires a
            # nonnegative semi-variable. At integer endpoints +/-1 the
            # union is still consecutive, even if zero wasn't in the box.
            adjacent = 1 if mode == 3 else 0
            if (lo is None or lo <= adjacent) and (hi is None or hi >= -adjacent):
                solver_modes[i] = mode - 2
                lo = None if lo is None else min(lo, 0)
                hi = None if hi is None else max(hi, 0)
            elif hi is not None and hi < 0:
                # Reflect the entire column without filling the gap to zero.
                lo, hi = -hi, None if lo is None else -lo
                signs[i] = -1
        bounds[i] = (lo, hi)

    try:
        from scipy.optimize import linprog
        if -1 in signs:
            import numpy as np
            from scipy.sparse import issparse

            def reflect(matrix):
                if matrix is None:
                    return None
                if issparse(matrix):
                    return matrix.multiply(signs)
                return np.asarray(matrix, dtype=float) * signs

            c = np.asarray(c, dtype=float).reshape(-1) * signs
            A, Aeq = reflect(A), reflect(Aeq)
        res = linprog(c, A_ub=A, b_ub=b, A_eq=Aeq, b_eq=beq,
                      bounds=bounds, method="highs", integrality=solver_modes if discrete else None)
        if not res.success:
            return {"ok": False, "why": res.message, "status": res.status}
        solution = res.x * signs if -1 in signs else res.x
        if discrete and any(mode in (1, 3) and abs(x - round(x)) > 1e-6
                            for mode, x in zip(modes, solution)):
            return {"ok": False, "why": "solver returned a non-integral solution"}
        out = {"ok": True, "x": list(solution), "fun": res.fun, "solver": "scipy.highs"}
        # scipy keeps duals nested per constraint block, NOT on the result root.
        # Reading res.marginals silently yields nothing and the shadow-price
        # question then gets answered by re-solving -- so read the right field.
        ineq = getattr(res, "ineqlin", None)
        if not discrete and ineq is not None and len(getattr(ineq, "marginals", [])):
            out["marginals"] = list(ineq.marginals)     # dual of each A row (min form)
            out["marginal_rows"] = list(range(len(ineq.marginals)))
        eq = getattr(res, "eqlin", None)
        if not discrete and eq is not None and len(getattr(eq, "marginals", [])):
            out["eq_marginals"] = list(eq.marginals)
        if getattr(res, "slack", None) is not None:
            out["slack"] = list(ineq.residual) if ineq is not None else list(res.slack)
        return _scrub(out)
    except ImportError:
        pass

    A, b, Aeq, beq = ([] if v is None else list(v) for v in (A, b, Aeq, beq))
    if len(A) != len(b) or len(Aeq) != len(beq) or any(len(row) != n for row in A + Aeq):
        return {"ok": False, "why": "constraint dimensions do not match"}
    if discrete:
        if not all(v == 1 for v in modes):
            return {"ok": False, "why": "mixed or semi-variable constraints need scipy"}
        return _bnb_small(c, A, b, Aeq, beq, bounds, n)
    if Aeq:
        return {"ok": False, "why": "equality constraints need scipy for continuous LPs"}

    # No scipy: real simplex, so the agent still ships an optimum AND the
    # shadow prices instead of refusing on the machine that has neither.
    try:
        r = _simplex_max(_neg(c), A, b, bounds)
    except _LPInfeasible as e:
        return {"ok": False, "why": str(e), "solver": "simplex"}
    # _simplex_max reports duals of the MAX problem it solved; this function's
    # contract is the MIN problem (scipy convention). Without the flip, the two
    # solver paths return shadow prices of opposite sign -- which is precisely
    # the kind of bug that survives a demo and dies in a competition.
    if r.get("ok") and "marginals" in r:
        r["marginals"] = [-m for m in r["marginals"]]
    return _scrub(r)


def solve_lp_max(profit, A, b, Aeq=None, beq=None, bounds=None):
    """Maximise ``profit`` -- the form a modelling report actually wants.

    Negates internally, because both solver paths minimise. That negation also
    flips the duals: scipy reports the marginals of the MINIMISATION, so for a
    maximisation each ``<=`` row's shadow price is the negated value, and that
    positive number is "value of one more unit of this resource".

    Shadow prices are LOCAL to the current basis. They are only valid until some
    other constraint starts binding; multiplying one by a proposed increase is
    the classic report error. Use ``shadow_price_analysis``, which re-solves and
    reports the range over which the marginal actually holds.
    """
    r = solve_lp(_neg(profit), A, b, Aeq, beq, bounds)
    if not r.get("ok"):
        return r
    r["max_objective"] = -r["fun"]
    if "marginals" in r:
        r["marginals"] = [-m for m in r["marginals"]]   # price of relaxing <= row
    if "eq_marginals" in r:
        r["eq_marginals"] = [-m for m in r["eq_marginals"]]
    del r["fun"]
    return r


class _LPInfeasible(Exception):
    pass


def _neg(v):
    return [-x for x in v]


def _simplex_max(c, A, b, bounds):
    """Big-M free tableau simplex for max c.x, A x <= b, x >= 0.

    Honest about its own limits: it handles the standard <= form with nonneg
    variables (i.e. almost every competition LP) and raises otherwise instead of
    silently returning something wrong.
    """
    if any(lo != 0 or hi is not None for lo, hi in bounds):
        raise _LPInfeasible("pure simplex needs bounds (0, None); install scipy")
    m, n = len(A), len(c)
    if any(bi < 0 for bi in b):
        raise _LPInfeasible("negative rhs; needs two-phase, install scipy")
    # tableau: [A | I | b] rows, objective row last
    T = [[float(A[i][j]) for j in range(n)] + [1.0 if k == i else 0.0 for k in range(m)]
         + [float(b[i])] for i in range(m)]
    obj = [-float(ci) for ci in c] + [0.0] * m + [0.0]
    basis = list(range(n, n + m))
    for _ in range(5000):
        piv_col = min(range(n + m), key=lambda j: obj[j])
        if obj[piv_col] >= -1e-12:
            x = [0.0] * n
            for i, bv in enumerate(basis):
                if bv < n:
                    x[bv] = T[i][-1]
            duals = [obj[n + i] for i in range(m)]
            return {"ok": True, "x": x, "fun": -obj[-1], "solver": "simplex(pure)",
                    "marginals": duals, "marginal_rows": list(range(m))}
        ratios = [(T[i][-1] / T[i][piv_col], i) for i in range(m) if T[i][piv_col] > 1e-12]
        if not ratios:
            raise _LPInfeasible("unbounded")
        _, piv_row = min(ratios)
        pv = T[piv_row][piv_col]
        T[piv_row] = [v / pv for v in T[piv_row]]
        for i in range(m):
            if i != piv_row and abs(T[i][piv_col]) > 1e-14:
                f = T[i][piv_col]
                T[i] = [a - f * bb for a, bb in zip(T[i], T[piv_row])]
        f = obj[piv_col]
        if abs(f) > 1e-14:
            obj = [a - f * bb for a, bb in zip(obj, T[piv_row])]
        basis[piv_row] = piv_col
    raise _LPInfeasible("iteration cap")


def _bnb_small(c, A, b, Aeq, beq, bounds, n, cap=200000):
    """Honest fallback: exhaustive search over integer boxes, only when the box
    is small enough to enumerate. Marks the result as enumerated, not solved."""
    grids = []
    for i in range(n):
        lo, hi = bounds[i]
        if lo is None or hi is None or not (math.isfinite(lo) and math.isfinite(hi)):
            return {"ok": False, "why": f"var {i} needs finite bounds to enumerate"}
        if hi - lo > 30:
            return {"ok": False, "why": f"var {i} range too wide to enumerate"}
        grids.append(range(lo, hi + 1))
    best = None
    seen = 0
    import itertools
    for x in itertools.product(*grids):
        seen += 1
        if seen > cap:
            return {"ok": False, "why": f"enumeration hit {cap} cap; need a real solver"}
        if A and b and any(sum(ai * xi for ai, xi in zip(row, x)) > bi + 1e-9
                           for row, bi in zip(A, b)):
            continue
        if Aeq and beq and any(abs(sum(ai * xi for ai, xi in zip(row, x)) - bi) > 1e-9
                               for row, bi in zip(Aeq, beq)):
            continue
        fun = sum(ci * xi for ci, xi in zip(c, x))
        if best is None or fun < best[0]:
            best = (fun, x)
    if best is None:
        return {"ok": False, "why": "infeasible over the enumerated box"}
    return {"ok": True, "x": list(best[1]), "fun": best[0],
            "solver": f"enumeration ({seen} points) -- verify with a real solver"}


# ---------------- numerics ----------------

def newton(f, df, x0, tol=1e-12, iters=100):
    x = x0
    for _ in range(iters):
        fx = f(x)
        if abs(fx) < tol:
            return {"ok": True, "root": x, "residual": fx, "iters": _ + 1}
        d = df(x)
        if d == 0:
            return {"ok": False, "why": "zero derivative"}
        x -= fx / d
    fx = f(x)
    if iters > 0 and abs(fx) < tol:
        return {"ok": True, "root": x, "residual": fx, "iters": iters}
    return {"ok": False, "why": "did not converge", "last": x, "residual": fx}


def bisect(f, a, b, tol=1e-12, iters=200):
    if not (math.isfinite(a) and math.isfinite(b) and math.isfinite(tol) and tol > 0):
        return {"ok": False, "why": "need finite endpoints and a positive finite tolerance"}
    fa, fb = f(a), f(b)
    if fa == 0 or fb == 0:
        return {"ok": True, "root": a if fa == 0 else b, "iters": 0}
    if not (math.isfinite(fa) and math.isfinite(fb)):
        return {"ok": False, "why": "non-finite function value at endpoint"}
    # Compare signs directly: multiplying tiny values can underflow to zero.
    if (fa < 0) == (fb < 0):
        return {"ok": False, "why": f"no sign change: f({a})={fa}, f({b})={fb}"}
    for i in range(iters):
        m = a / 2 + b / 2
        fm = f(m)
        if not math.isfinite(fm):
            return {"ok": False, "why": "non-finite function value", "last": m}
        if abs(fm) < tol or abs(b / 2 - a / 2) < tol:
            return {"ok": True, "root": m, "iters": i + 1}
        if (fa < 0) != (fm < 0):
            b = m
        else:
            a, fa = m, fm
    return {"ok": False, "why": "did not converge", "last": a / 2 + b / 2, "iters": iters}


def rk4(f, y0, t0, t1, n=1000):
    """Integrate with one derivative per state component at every stage.

    f(t, y) must leave y unchanged. A wrong derivative length raises ValueError
    rather than silently dropping state variables from the trajectory.
    """
    h = (t1 - t0) / n
    t, y = t0, list(y0) if isinstance(y0, (list, tuple)) else [y0]
    size = len(y)

    def slope(time, state, stage):
        values = f(time, state)
        # Snapshot each stage: a callback can return a generator or reuse
        # its output buffer. One extra item suffices to detect excess data.
        if type(values) is not list and type(values) is not tuple:
            values = tuple(islice(values, size + 1))
        if len(values) != size:
            raise ValueError(f"rk4 {stage}: derivative must have length {size}")
        return tuple(values)

    traj = [(t, list(y))]
    for _ in range(n):
        k1 = slope(t, y, "k1")
        k2 = slope(t + h / 2, [a + h * b / 2 for a, b in zip(y, k1)], "k2")
        k3 = slope(t + h / 2, [a + h * b / 2 for a, b in zip(y, k2)], "k3")
        k4 = slope(t + h, [a + h * b for a, b in zip(y, k3)], "k4")
        y = [a + h * (b + 2 * c + 2 * d + e) / 6
             for a, b, c, d, e in zip(y, k1, k2, k3, k4)]
        t += h
        traj.append((t, list(y)))
    return traj


# ---------------- stats the judges actually check ----------------

def describe(xs, label=""):
    """Summarize observations; omit missing values in supported numeric samples."""
    sample = []
    special = False
    for x in xs:
        kind = type(x)
        # Keep native numeric inputs on the ordinary hot path.
        if kind is float:
            if x != x:
                continue
        elif kind is int:
            pass
        elif x is None:
            continue
        elif isinstance(x, float):
            if math.isnan(x):
                continue
        elif isinstance(x, int):
            pass
        elif isinstance(x, Integral) or (isinstance(x, Real) and x != x):
            # Keep original types until the remaining sample is classified.
            special = True
        sample.append(x)

    normalized = False
    if special:
        clean = [
            x for x in sample
            if isinstance(x, (int, float, Integral)) or not (isinstance(x, Real) and x != x)
        ]
        if all(isinstance(x, Integral) for x in clean):
            # statistics.stdev expects native integer arithmetic. Restrict
            # lossless promotion to wholly integral samples; promoting just
            # one member of a mixed NumPy sample can distort comparisons and
            # cause fixed-width floating overflow in median or quantiles.
            sample = [x if isinstance(x, int) else int(x) for x in clean]
            normalized = True
        elif len(clean) != len(sample):
            if all(type(x) in (int, float, bool) for x in clean):
                sample = clean
                normalized = True
            elif isinstance(clean[0], Real) and all(type(x) is type(clean[0]) for x in clean):
                # A previously unsupported floating sample containing NaN
                # may overflow or underflow in its narrow dtype. Only use the
                # existing native arithmetic if every retained value converts
                # exactly; never round an extended-precision observation.
                try:
                    native = [float(x) for x in clean]
                    exact = all(
                        math.isfinite(v) and v.as_integer_ratio() == x.as_integer_ratio()
                        for x, v in zip(clean, native)
                    )
                except (AttributeError, TypeError, ValueError, OverflowError):
                    exact = False
                if not exact:
                    raise ValueError("missing-observation sample cannot be represented losslessly as native floats")
                sample = native
                normalized = True
        # Otherwise keep the legacy mixed-type behavior, rather than
        # widening the accepted domain of an unverified combination.
    xs = sample
    n = len(xs)
    if n == 0:
        return {"label": label, "n": 0}
    out = {
        "label": label, "n": n,
        "mean": statistics.fmean(xs),
        "median": statistics.median(xs),
        "sd": statistics.stdev(xs) if n > 1 else 0.0,
        "min": min(xs), "max": max(xs),
    }
    out["cv"] = out["sd"] / out["mean"] if out["mean"] else None
    if n >= 2:
        # "inclusive" (method 7) is the convention numpy.quantile, pandas, and
        # most Chinese textbooks use; statistics' own default is "exclusive"
        # (method 6) and quietly gives a different IQR. Pinning it here, and
        # reporting it, so two readers of the same table cannot get two numbers.
        q = statistics.quantiles(xs, n=4, method="inclusive")
        out.update(q1=q[0], q3=q[2], iqr=q[2] - q[0], quantile_method="inclusive")
    if n >= 3:
        out["skew"] = _skew(xs, out["sd"])
    if normalized and any(k != "label" and isinstance(v, Real) and not -math.inf < v < math.inf
                          for k, v in out.items()):
        raise ValueError("descriptive statistics exceed the supported numeric range")
    return out


def _skew(xs, s):
    n = len(xs)
    m = statistics.fmean(xs)
    # Reuse the sample SD: squaring raw deviations here can overflow or
    # underflow even when the standard deviation itself is representable.
    if s == 0:
        return 0.0
    return (n / ((n - 1) * (n - 2))) * sum(((x - m) / s) ** 3 for x in xs)


def _repeatable_sample(values):
    # The mean, centered sums and residuals must see the same observations.
    # Keep ordinary sequences and arrays in place; snapshot one-shot inputs.
    if not hasattr(values, "__len__") or iter(values) is values:
        return tuple(values)
    return values


def _has_nonfinite_observations(values):
    try:
        # A fast pass for ordinary finite data without importing numpy.
        if all(map(math.isfinite, values)):
            return False
    except (TypeError, ValueError, OverflowError):
        pass
    # Check in the original precision: float conversion can overflow for
    # finite extended-precision reals. Leave unsupported types to the existing
    # arithmetic rather than misclassifying them as NaN or infinity.
    return any(isinstance(value, Real) and not -math.inf < value < math.inf
               for value in values)


def pearson(xs, ys):
    xs, ys = _repeatable_sample(xs), _repeatable_sample(ys)
    n = len(xs)
    if n == 0 or n != len(ys):
        return {"ok": False, "why": "expected non-empty x and y of equal length"}
    if _has_nonfinite_observations(xs) or _has_nonfinite_observations(ys):
        return {"ok": False, "why": "x and y observations must be finite"}
    mx, my = statistics.fmean(xs), statistics.fmean(ys)
    num = sum((a - mx) * (b - my) for a, b in zip(xs, ys))
    sxx = sum((a - mx) ** 2 for a in xs)
    syy = sum((b - my) ** 2 for b in ys)
    product = sxx * syy
    # The product may overflow or lose precision in the subnormal range
    # even when both sums are finite.
    den = math.sqrt(product) if sys.float_info.min <= product < math.inf else math.sqrt(sxx) * math.sqrt(syy)
    if den == 0:
        return {"ok": False, "why": "zero variance"}
    r = num / den
    if n > 2:
        t = r * math.sqrt((n - 2) / (1 - r * r)) if abs(r) < 1 else math.copysign(float("inf"), r)
        return {"ok": True, "r": r, "r2": r * r, "t": t, "df": n - 2}
    return {"ok": True, "r": r, "r2": r * r}


def ols(xs, ys):
    """Simple least squares with the residuals the report needs."""
    xs, ys = _repeatable_sample(xs), _repeatable_sample(ys)
    n = len(xs)
    if n == 0 or n != len(ys):
        return {"ok": False, "why": "expected non-empty x and y of equal length"}
    if _has_nonfinite_observations(xs) or _has_nonfinite_observations(ys):
        return {"ok": False, "why": "x and y observations must be finite"}
    mx, my = statistics.fmean(xs), statistics.fmean(ys)
    sxx = sum((a - mx) ** 2 for a in xs)
    sxy = sum((a - mx) * (b - my) for a, b in zip(xs, ys))
    if sxx == 0:
        return {"ok": False, "why": "no x variance"}
    b1 = sxy / sxx
    b0 = my - b1 * mx
    pred = [b0 + b1 * a for a in xs]
    res = [y - p for y, p in zip(ys, pred)]
    ss_tot = sum((y - my) ** 2 for y in ys)
    ss_res = sum(e * e for e in res)
    r2 = 1 - ss_res / ss_tot if ss_tot else None
    mse = ss_res / (n - 2) if n > 2 else None
    se_b1 = math.sqrt(mse / sxx) if mse is not None else None
    return {"ok": True, "intercept": b0, "slope": b1, "r2": r2,
            "rmse": math.sqrt(ss_res / n), "residuals": res,
            "se_slope": se_b1,
            "t_slope": (b1 / se_b1) if se_b1 else None,
            "note": "n=%d; with small n report the CI, not just the point estimate" % n}


def shadow_price_analysis(profit, A, b, row, delta, bounds=None, sweep=25):
    """Where the shadow price stops being the answer.

    The classic report error: take the dual price and multiply by the proposed
    change. Dual prices are LOCAL -- they hold only until the basis changes, and
    competition problems are picked precisely so that the naive product is wrong.

    Returns the local marginal, the realised gain for ``delta``, the largest
    increase that still earns the full marginal, and a verdict sentence.
    """
    base = solve_lp_max(profit, A, b, bounds=bounds)
    if not base.get("ok"):
        return {"ok": False, "why": base.get("why")}
    local = base["marginals"][row]

    def obj_at(v):
        bb = list(b)
        bb[row] = v
        r = solve_lp_max(profit, A, bb, bounds=bounds)
        return r.get("max_objective") if r.get("ok") else None

    target = b[row] + delta
    realised = obj_at(target)
    if realised is None:
        return {"ok": False, "why": "could not solve target rhs; no realised gain available"}
    gain = realised - base["max_objective"]

    # Walk outward until the realised slope departs from the dual price.
    # The value function of an LP is piecewise-linear and concave in the rhs, so
    # "slope still equals the dual" is true on an initial interval and false
    # after it -- which makes it binary-searchable. A fixed grid was wrong here:
    # it reported the last grid point inside the range (4.8) instead of the
    # actual basis change (5.0).
    def earns_full(t):
        """True while the value function still rises exactly at the dual price.

        Compares gain(t) against local*t directly. The obvious-looking slope
        form, (gain(t))/t, is numerically undefined as t->0 and made this return
        0.0 for a problem whose true answer is 5.0.

        Tolerance is ABSOLUTE, not relative to local*t: the only error here is
        the solver's own residual (~1e-15), which does not scale with t. A
        relative tolerance let the search overshoot the real basis change by
        ~5e-6 and report 5.000005.
        """
        if t <= 0:
            return True
        g = obj_at(b[row] + t)
        if g is None:
            return False
        expect = local * t
        return abs((g - base["max_objective"]) - expect) <= 1e-9

    hi = max(abs(delta), 1.0) * 8
    if earns_full(hi):
        valid_upto = hi          # still valid past the probed horizon
    else:
        lo = 0.0                 # earns_full(0) is true by definition: bisect-safe
        for _ in range(max(sweep, 60)):
            mid = (lo + hi) / 2
            if earns_full(mid):
                lo = mid
            else:
                hi = mid
        valid_upto = lo

    naive = local * delta
    warn = gain is not None and abs(gain - naive) > 1e-6 * max(1.0, abs(naive))
    verdict = (
        f"影子价格 {local:g} 只在 A 增加不超过 {valid_upto:g} 吨的范围内成立。"
        + (f"题目给的 {delta:g} 吨已超出该范围，实际增益是 {gain:g} 而不是 {naive:g}；"
           f"直接相乘会高估 {naive - gain:g}。" if warn
           else f" {delta:g} 吨在范围内，{naive:g} 可以直接用。")
    )
    return _scrub({"ok": True, "local_marginal": local, "delta": delta,
                   "naive_product": naive, "realised_gain": gain,
                   "valid_increase_upto": valid_upto, "naive_product_is_wrong": warn,
                   "verdict": verdict, "base": base})


def sensitivity(base, param, deltas=(0.9, 0.95, 1.0, 1.05, 1.1)):
    """弹性表：base 需返回可无损转换为 int/float 的单一有限实数指标。

    spread 仅统计成功的有限样本；混合数值超出原生计算范围时为 None。
    robust 要求每个扰动点都成功，样本至少两个且全部为正值，
    再按原来的 20% 阈值判断。
    """
    rows, vals = [], []
    for d in deltas:
        point = param * d
        try:
            value = base(point)
            if not isinstance(value, Real) or not -math.inf < value < math.inf:
                raise ValueError("expected a finite real scalar")
            # Use native unbounded ints for fixed-width NumPy integer scalars.
            # Promote other scalar types only when their value is preserved.
            # Mixing arbitrary-precision numbers with native floats can raise
            # outside the per-sample error handling or round away precision.
            metric = int(value) if isinstance(value, Integral) else value
            if type(metric) not in (int, float):
                native = float(metric)
                if native != metric or not math.isfinite(native):
                    raise ValueError("expected a scalar exactly representable as int or float")
                metric = native
            vals.append(metric)
            rows.append({"delta": d, "param": point, "value": value})
        except Exception as e:
            rows.append({"delta": d, "param": point, "value": None,
                         "error": f"{type(e).__name__}: {e}"})
    try:
        spread = (max(vals) - min(vals)) if len(vals) >= 2 else None
    except OverflowError:
        # Native int/float subtraction can fail when the int is beyond
        # float range. Keep the rows but never certify an unavailable spread.
        spread = None
    robust = False
    if spread is not None and len(vals) == len(rows) and min(vals) > 0:
        # Keep the ordinary strict threshold test. If summation or conversion
        # overflows or the threshold underflows, compare the same inequality
        # exactly: 5 * count * (max - min) < sum. Floating-point rescaling can
        # round the strict boundary to the wrong side.
        try:
            threshold = 0.2 * (sum(vals) / len(vals))
        except (OverflowError, FloatingPointError):
            threshold = math.inf
        if 0 < threshold < math.inf:
            robust = spread < threshold
        elif all(isinstance(v, int) for v in vals):
            robust = 5 * len(vals) * spread < sum(vals)
        else:
            from fractions import Fraction

            exact_spread = Fraction(max(vals)) - Fraction(min(vals))
            robust = 5 * len(vals) * exact_spread < sum(Fraction(v) for v in vals)
    return {"rows": rows, "spread": spread, "robust": bool(robust)}


# ---------------- plotting: PNG when matplotlib exists, ASCII always ----------------

def ascii_plot(xs, ys, width=64, height=16, title="", marker="#", *,
               _finite_labels=False):
    """Terminal chart. Exists because a competition VM often has no matplotlib,
    and a figure in the report is not optional either way."""
    pts = [(x, y) for x, y in zip(xs, ys) if x is not None and y is not None]
    if len(pts) < 2:
        return "[ascii_plot] need at least two points"
    x0, x1 = min(p[0] for p in pts), max(p[0] for p in pts)
    y0, y1 = min(p[1] for p in pts), max(p[1] for p in pts)
    # The new numeric path must not report distinct observations on an
    # axis whose endpoints collapse at the renderer's display precision.
    if _finite_labels and any(a != b and f"{a:.3g}" == f"{b:.3g}"
                              for a, b in ((x0, x1), (y0, y1))):
        raise ValueError("ASCII axis endpoints must be distinguishable")
    if x1 == x0:
        x1 = x0 + 1
    if y1 == y0:
        y1 = y0 + 1
    grid = [[" "] * width for _ in range(height)]
    for x, y in pts:
        col = int(round((x - x0) / (x1 - x0) * (width - 1)))
        row = int(round((y1 - y) / (y1 - y0) * (height - 1)))
        grid[row][col] = marker
    lines = ([title] if title else [])
    if _finite_labels:
        # A fixed number of exact label checks only on the new numeric path.
        # Keep the existing renderer, including its display precision, rather
        # than accepting a misleading label after cancellation or overflow.
        from fractions import Fraction
        exact_high = Fraction(y1)
        exact_span = exact_high - Fraction(y0)
    for i, row in enumerate(grid):
        value = y1 - i * (y1 - y0) / (height - 1)
        if _finite_labels:
            if not math.isfinite(value):
                raise ValueError("ASCII axis labels must be finite")
            if len(f"{value:.3g}") > 9:
                raise ValueError("ASCII axis label exceeds the fixed-width axis")
            expected = float(exact_high - i * exact_span / (height - 1))
            if value != expected and f"{value:.3g}" != f"{expected:.3g}":
                raise ValueError("ASCII axis label lost precision")
        label = f"{value:>9.3g} |"
        lines.append(label + "".join(row))
    lines.append(" " * 10 + "+" + "-" * width)
    lines.append(" " * 11 + f"{x0:<{width // 2}.3g}{x1:>{width - width // 2}.3g}")
    return "\n".join(lines)


def _native_plot_number(value):
    """Lossless conversion for numeric samples newly supported by plot()."""
    if value is None:
        return None
    if isinstance(value, Integral):
        return int(value)
    if isinstance(value, Real):
        native = float(value)
        ratio = getattr(value, "as_integer_ratio", None)
        if math.isfinite(native) and ratio and ratio() == native.as_integer_ratio():
            return native
    raise ValueError("numeric observation is not losslessly representable")


def plot(xs, ys, path="out/fig.png", title="", xlabel="x", ylabel="y", kind="line"):
    """Write a real figure when matplotlib is installed; report honestly when not.

    Never silently returns nothing -- the caller gets the ASCII fallback text so
    the number still reaches the report. Categorical bars use the same zero-based
    positions as the PNG, with an ordered key for their labels.
    """
    category_labels = []
    # Restrict the categorical path to built-in sized sequences. The
    # stdlib fallback also accepts streams; do not probe or size them.
    if (kind == "bar" and type(xs) in (list, tuple) and type(ys) in (list, tuple)
            and xs and all(isinstance(label, str) for label in xs)):
        category_labels = list(xs)
        if len(category_labels) != len(ys):
            return {"ok": False, "why": "bar labels and values must have equal lengths"}

    def render_ascii(values, heading):
        coords = range(len(category_labels)) if category_labels else xs
        chart = ascii_plot(coords, values, title=heading)
        if category_labels:
            chart += "\nCategories by x index: " + json.dumps(category_labels, ensure_ascii=False)
        return chart

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return {"ok": False, "why": "matplotlib not installed",
                "ascii": render_ascii(ys, f"{title} [{xlabel} vs {ylabel}]")}
    fig, ax = plt.subplots(figsize=(6, 4), dpi=150)
    if kind == "bar":
        ax.bar(range(len(ys)), ys)
        ax.set_xticks(range(len(ys)))
        if xs and all(isinstance(v, str) for v in xs):
            ax.set_xticklabels(xs, rotation=30, ha="right")
    elif kind == "scatter":
        ax.scatter(xs, ys, s=14)
    else:
        ax.plot(xs, ys, marker="o", ms=3)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(alpha=.3)
    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    if category_labels or all(isinstance(v, (int, float)) for v in ys):
        # The numeric bar PNG uses index positions, not arbitrary x values.
        # Apply the same honesty guard as for scientific-array summaries.
        if (kind == "bar" and not category_labels and type(xs) in (list, tuple)
                and all(type(v) in (int, float) for v in xs)
                and (len(xs) != len(ys) or any(x != i for i, x in enumerate(xs)))):
            chart = "[ascii_plot] numeric observations outside supported ASCII range"
        else:
            chart = render_ascii(ys, title)
    elif all(isinstance(v, Real) for v in ys):
        # NumPy integers and narrow floats are numeric observations, not
        # category indices. Convert both axes losslessly before computing
        # coordinates to avoid narrow-dtype arithmetic overflow.
        try:
            coords = map(_native_plot_number, xs)
            if kind == "bar":
                # Numeric bars are positioned at indices in the PNG. Do not
                # present a different x domain in this new numeric summary.
                indices = range(len(ys))
                if any(x != i for x, i in zip(coords, indices, strict=True)):
                    raise ValueError("ASCII bar coordinates differ from PNG")
                coords = indices
            chart = ascii_plot(coords, map(_native_plot_number, ys),
                               title=title, _finite_labels=True)
        except (ArithmeticError, ValueError, TypeError):
            # The PNG has already been written. Do not substitute fabricated
            # ordinal values for an unrepresentable numerical sample.
            chart = "[ascii_plot] numeric observations outside supported ASCII range"
    else:
        chart = render_ascii(range(len(ys)), title)
    return {"ok": True, "path": path, "ascii": chart}


def feval(expr, **vars):
    """sympy-backed evaluation so a formula from the write-up can be checked
    against a number instead of trusted. Returns None when it does not parse."""
    try:
        import sympy
        e = sympy.sympify(expr)
        return float(e.subs({k: sympy.Symbol(k) and v for k, v in vars.items()}))
    except Exception as e:
        return {"ok": False, "why": f"{type(e).__name__}: {e}"}

def table(rows, headers=None, align=None):
    rows = [[("" if v is None else (f"{v:.4f}" if isinstance(v, float) else str(v)))
             for v in r] for r in rows]
    headers = [str(h) for h in (headers or (range(len(rows[0])) if rows else []))]
    widths = [max(len(h), *(len(r[i]) for r in rows)) if rows else len(h)
              for i, h in enumerate(headers)]
    sep = "+".join("-" * (w + 2) for w in widths)
    out = [sep, "| " + " | ".join(h.ljust(widths[i]) for i, h in enumerate(headers)) + " |", sep]
    for r in rows:
        out.append("| " + " | ".join(c.ljust(widths[i]) for i, c in enumerate(r)) + " |")
    out.append(sep)
    return "\n".join(out)


def save(obj, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, ensure_ascii=False, indent=2, default=str)
    return path
