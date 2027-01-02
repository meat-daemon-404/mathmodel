"""Regression tests. Run:  python test_tools.py

The two solver paths (scipy / pure simplex) must agree on BOTH the optimum and
the shadow prices -- they previously disagreed on sign, which is invisible in a
demo and fatal in a report.
"""
from __future__ import annotations

import os
import sys
import tempfile

# Explicit and OS-correct: the earlier one-liner keyed on "/" and so did nothing
# on Windows, where __file__ uses backslashes -- it only ever worked because the
# script happened to sit beside the module. Now they live in sibling dirs.
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "engine"))
OUT_DIR = os.path.join(HERE, "out")

import tools_modelling as tm  # noqa: E402

PASS, FAIL = 0, 0


def check(name, got, want, tol=1e-6):
    global PASS, FAIL
    ok = _close(got, want, tol)
    print(("  ok   " if ok else "  FAIL ") + name)
    if not ok:
        print(f"        got  {got}\n        want {want}")
        FAIL += 1
    else:
        PASS += 1


def _close(a, b, tol):
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_close(x, y, tol) for x, y in zip(a, b))
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(a - b) <= tol * max(1.0, abs(b))
    return a == b


def _no_scipy():
    for m in [k for k in sys.modules if k.startswith("scipy")]:
        del sys.modules[m]
    sys.modules["scipy"] = None
    sys.modules["scipy.optimize"] = None


def _with_scipy():
    for m in [k for k in sys.modules if k.startswith("scipy")]:
        del sys.modules[m]


# ---------------------------------------------------------------- LP
PROFIT = [3, 4]
A = [[2, 1], [1, 3], [1, 1]]
B = [100, 90, 60]

print("LP optimum (the statement problem)")
r = tm.solve_lp_max(PROFIT, A, B)
check("scipy x", r["x"], [42.0, 16.0])
check("scipy max profit", r["max_objective"], 190.0)
check("scipy shadow prices", r["marginals"], [1.0, 1.0, 0.0])
check("scipy slack", r["slack"], [0.0, 0.0, 2.0])

print("\nPure simplex must agree with scipy (optimum AND dual signs)")
_no_scipy()
s = tm.solve_lp_max(PROFIT, A, B)
check("simplex solver used", s["solver"], "simplex(pure)")
check("simplex x", s["x"], [42.0, 16.0])
check("simplex max profit", s["max_objective"], 190.0)
check("simplex shadow prices == scipy's", s["marginals"], r["marginals"])
_with_scipy()

print("\nmin-form contract: solve_lp minimises, duals follow that form")
_no_scipy()
mn = tm.solve_lp([-3, -4], A, B)
_with_scipy()
ms = tm.solve_lp([-3, -4], A, B)
check("simplex min fun", mn["fun"], ms["fun"])
check("simplex min marginals sign-match", mn["marginals"], ms["marginals"])

print("\nInteger and equality constraints")
ip = tm.solve_lp([-1], [[2]], [3], bounds=[(0, 2)], integrality=[1])
check("integrality is not silently relaxed", ip["x"], [1])
check("integer optimum", ip["fun"], -1)
check("no LP prices on integer solutions", "marginals" in ip, False)
ip = tm.solve_lp([-1], [[1], [-1]], [1, 0], bounds=[(-4.25, .5)], integrality=1)
check("fractional upper bound is not an integer optimum", ip["x"], [0])
ip = tm.solve_lp([3, 2], [[-1, -1], [3, 3]], [2, 3], bounds=[(-1.25, 3.5), (-1.25, 2.5)], integrality=1)
check("fractional box keeps the best feasible corner", ip["fun"], -5)
check("integer box contains no integer", tm.solve_lp([1], bounds=(.2, .9), integrality=1)["ok"], False)
mixed = tm.solve_lp([-2, -1], [[1, 1]], [2], bounds=[(0, 1.5), (0, 1.5)], integrality=[1, 0])
check("mixed problem respects integer column", mixed["x"], [1, 1])
eq = tm.solve_lp_max([2], [[1]], [5], Aeq=[[1]], beq=[3])
check("max equality price sign", eq["eq_marginals"], [2])

print("\nZero-or-interval variables")
# The five feasible points are (0, 2..4) and (2, 2..3). Passing 2.25
# straight through presolve can give the feasible but suboptimal (0, 4).
semi = tm.solve_lp([-1, -1], [[4, 1]], [11], bounds=[(2, 2.25), (2, 4)], integrality=[3, 1])
check("semi-integer optimum", semi["x"], [2, 3])
check("semi-integer objective", semi["fun"], -5)
check("empty active integer interval still allows zero",
      tm.solve_lp([-1], bounds=(1.2, 1.8), integrality=3)["x"], [0])
check("only zero cannot meet a positive equality",
      tm.solve_lp([1], Aeq=[[1]], beq=[1], bounds=(1.2, 1.8), integrality=3)["ok"], False)
check("signed semi-integer interval containing zero",
      tm.solve_lp([1], bounds=(-2.4, 1.3), integrality=3)["x"], [-2])
check("zero and consecutive negative integers form an ordinary interval",
      tm.solve_lp([1], [[-1]], [200000], bounds=(None, -1), integrality=3)["x"], [-200000])
check("zero remains available next to a positive integer interval",
      tm.solve_lp([1], bounds=(1, None), integrality=3)["x"], [0])
check("semi-continuous keeps fractional endpoints",
      tm.solve_lp([1], bounds=(-2.4, -1.3), integrality=2)["x"], [-2.4])
check("negative semi-continuous interval keeps the gap to zero",
      tm.solve_lp([1], [[-1]], [1], bounds=(-2.4, -1.3), integrality=2)["x"], [0])
from scipy.sparse import csr_matrix
signed = tm.solve_lp([1, -1], csr_matrix([[-4, 1]]), [11],
                     Aeq=csr_matrix([[1, 1]]), beq=[1],
                     bounds=[(-2.25, -2), (0, 4)], integrality=[3, 1])
check("reflected sparse inequalities and equality", signed["x"], [-2, 3])
check("reflected objective and slack", [signed["fun"], *signed["slack"]], [-5, 0])

# ---------------------------------------------------------------- shadow trap
print("\nShadow-price scope (the classic report error)")
sp = tm.shadow_price_analysis(PROFIT, A, B, row=0, delta=10)
check("local marginal u1", sp["local_marginal"], 1.0)
check("naive 10*u1", sp["naive_product"], 10.0)
check("REALISED gain is only 5", sp["realised_gain"], 5.0)
check("naive product is flagged wrong", sp["naive_product_is_wrong"], True)
check("valid increase upto", sp["valid_increase_upto"], 5.0)
check("new objective at +10", sp["base"]["max_objective"] + sp["realised_gain"], 195.0)

print("\nIn-scope change must NOT be flagged")
sp2 = tm.shadow_price_analysis(PROFIT, A, B, row=0, delta=3)
check("delta 3 realised", sp2["realised_gain"], 3.0)
check("delta 3 naive ok", sp2["naive_product_is_wrong"], False)

# A tighter resource bound can make the target infeasible; never certify a gain.
check("shadow analysis rejects infeasible target",
      tm.shadow_price_analysis([1], [[1]], [1], row=0, delta=-2)["ok"], False)
_no_scipy()
check("simplex shadow analysis rejects infeasible target",
      tm.shadow_price_analysis([1], [[1]], [1], row=0, delta=-2)["ok"], False)
_with_scipy()

# ---------------------------------------------------------------- numerics
print("\nNumerics")
check("bisect", tm.bisect(lambda x: x ** 2 - 2, 1, 2)["root"], 2 ** 0.5)
check("bisect left endpoint", tm.bisect(lambda x: x, 0, 1)["root"], 0)
check("bisect right endpoint", tm.bisect(lambda x: x, -1, 0)["iters"], 0)
check("bisect reversed bracket", tm.bisect(lambda x: x - .2, 1, 0)["root"], .2)
check("bisect cap is not convergence", tm.bisect(lambda x: x*x - 2, 1, 2, iters=1)["ok"], False)
check("bisect rejects NaN", tm.bisect(lambda x: x if x else float("nan"), -1, 1)["ok"], False)
check("bisect sign underflow", tm.bisect(lambda x: 1e-200, -1, 1)["ok"], False)
check("newton", tm.newton(lambda x: x ** 2 - 2, lambda x: 2 * x, 1.0)["root"], 2 ** 0.5)
last_step = tm.newton(lambda x: x - 1, lambda x: 1, 0.0, iters=1)
check("newton accepts convergence on final permitted update",
      last_step, {"ok": True, "root": 1.0, "residual": 0.0, "iters": 1})
check("newton cap is not convergence",
      tm.newton(lambda x: x*x - 2, lambda x: 2*x, 1.0, iters=1)["ok"], False)
traj = tm.rk4(lambda t, y: [-y[0]], [1.0], 0, 1, n=200)
check("rk4 exp decay", traj[-1][1][0], 2.718281828 ** -1, 1e-4)
# A short elapsed interval keeps the intermediate time stages distinct.
# For y'=2*s/duration**2 the exact solution is y=(s/duration)**2.
duration = 2 ** -10
short_traj = tm.rk4(lambda s, y: [2 * s / duration**2], 0, 0, duration, n=4)
check("rk4 short elapsed interval", short_traj,
      [(i * duration / 4, [(i / 4) ** 2]) for i in range(5)], 0)
check("rk4 one-shot slopes keep both variables",
      tm.rk4(lambda t, y: iter((1, 2)), (2, 3), 0, 1, 2)[-1][1], [3, 5])

# A callback may reuse its output list, but every stage needs its own values.
buffer = [0.0]


def ramp(t, y):
    buffer[0] = t
    return buffer


check("rk4 snapshots the four slopes", tm.rk4(ramp, 0, 0, 1, 1)[-1][1], [0.5])
for stage in range(1, 5):
    for width in (1, 3):
        rows = [(1, 2)] * 4
        rows[stage - 1] = iter(range(width))
        slopes = iter(rows)
        try:
            tm.rk4(lambda t, y: next(slopes), [2, 3], 0, 1, 1)
        except ValueError as exc:
            rejected = f"k{stage}" in str(exc)
        else:
            rejected = False
        check(f"rk4 rejects length {width} at k{stage}", rejected, True)

print("\nStats")
d = tm.describe([2, 4, 4, 4, 5, 5, 7, 9])
check("mean", d["mean"], 5.0)
check("median", d["median"], 4.5)
# Q1=4.0 Q3=5.5 -> IQR 1.5, cross-checked against numpy.quantile. "exclusive"
# (statistics' own default) would give 2.5; the method is pinned and reported.
check("iqr (inclusive, == numpy)", d["iqr"], 1.5)
check("quantile method declared", d["quantile_method"], "inclusive")
o = tm.ols([1, 2, 3, 4], [2, 4, 6, 8])
check("ols slope", o["slope"], 2.0)
check("ols r2", o["r2"], 1.0)
check("ols exact fit slope standard error", o["se_slope"], 0.0)
check("ols exact fit t statistic undefined", o["t_slope"], None)
check("ols two observations slope standard error undefined",
      tm.ols([1, 2], [2, 4])["se_slope"], None)
check("pearson", tm.pearson([1, 2, 3], [1, 2, 3])["r"], 1.0)

# Pearson correlation is invariant under positive rescaling of both samples.
# Each sum of squares remains finite, but their product can exceed float range.
for scale in (1e-100, 1e-81, 1e100):
    result = tm.pearson([-scale, 0, scale], [-scale, scale, 0])
    check(f"Pearson at scale {scale}", result.get("r"), 0.5)


# A truncated zip combined with full-series means can give plausible but
# invalid coefficients. A one-shot iterator must survive all passes too.
for stat in (tm.pearson, tm.ols):
    name = stat.__name__
    for xs, ys in (([1, 2, 3], [2, 4]), ([1, 2], [2, 4, 6]), ([], [])):
        result = stat(xs, ys)
        check(f"{name} rejects lengths {len(xs)}/{len(ys)}",
              result.get("ok") is False and bool(result.get("why")), True)
    check(f"{name} rejects one pair", stat([1], [2])["ok"], False)
    check(f"{name} iterator pairs", stat(iter([1, 2, 3]), iter([2, 4, 6])),
          stat([1, 2, 3], [2, 4, 6]))

    # Equal lengths are necessary but not sufficient: one non-finite
    # observation must not produce a successful result full of NaNs.
    bad_sample = {"ok": False, "why": "x and y observations must be finite"}
    for invalid in ("nan", "inf", "-inf"):
        bad = [2, float(invalid), 6, 8]
        check(f"{name} rejects x {invalid}", stat(bad, [1, 2, 3, 4]), bad_sample)
        check(f"{name} rejects y {invalid} in iterator",
              stat([1, 2, 3, 4], iter(bad)), bad_sample)
    check(f"{name} rejects opposing infinities",
          stat([float("inf"), -float("inf")], [1, 2]), bad_sample)
    check(f"{name} retains shape precedence for non-finite input",
          stat([float("nan"), 2], [1]),
          {"ok": False, "why": "expected non-empty x and y of equal length"})

# A perfect correlation still has an infinite t statistic. The new check
# applies to observations, not to legitimate outputs.
check("perfect Pearson t remains infinite",
      tm.pearson([1, 2, 3, 4], [2, 4, 6, 8])["t"] == float("inf"), True)
check("perfect negative Pearson t is negative infinite",
      tm.pearson([1, 2, 3, 4], [8, 6, 4, 2])["t"] == -float("inf"), True)

print("\nDegenerate inputs must degrade, not crash")
check("describe empty", tm.describe([])["n"], 0)

# Skewness is dimensionless: changing measurement units must not turn a
# finite asymmetric sample into a symmetric one or cause overflow.
for scale in (1e-200, 1e200):
    try:
        skew = tm.describe([v * scale for v in (1.0, 2.0, 4.0)])["skew"]
    except OverflowError:
        skew = None
    check(f"describe skew invariant at scale {scale}", skew, 0.9352195295828241)

# A NumPy integer observation has the same exact value as a Python int.
# Filtering missing observations must also work for non-native floating NaNs.
import numpy as np
for dtype in (np.int8, np.int64, np.uint64):
    sample = np.array([2, 4, 6, 8], dtype=dtype)
    check(f"describe NumPy {dtype.__name__} matches native integers",
          tm.describe(sample), tm.describe([2, 4, 6, 8]))
for dtype in (np.float16, np.float32, np.float64, np.longdouble):
    sample = [dtype(2), dtype("nan"), None, dtype(4), dtype(6)]
    # float64 already followed the old native-float NaN filter; the newly
    # supported non-native dtype path instead uses losslessly promoted values.
    expected = [sample[0], sample[3], sample[4]] if isinstance(sample[1], float) else [float(sample[i]) for i in (0, 3, 4)]
    check(f"describe ignores {dtype.__name__} NaNs in one-shot input",
          tm.describe(iter(sample)), tm.describe(expected))
    check(f"describe all-missing {dtype.__name__} preserves empty result",
          tm.describe([dtype("nan"), None]), {"label": "", "n": 0})

check("describe wholly integral observations with non-native missing value",
      tm.describe([np.int64(7), np.float16("nan"), True]), tm.describe([7, True]))

# Do not widen the old mixed NumPy integer/float domain by promoting just
# the integer. Weak scalar coercion can otherwise report nonsensical extrema
# or overflow an ordinary finite sample's quantiles.
for sample in (
    [np.int16(22000), np.float16(1)],
    [np.int64(2**63 - 1), np.float16(1)],
    [np.uint64(2**64 - 1), np.float64(2**64)],
    [np.float16("nan"), np.int64(7), np.float16(3)],
):
    try:
        tm.describe(sample)
    except (TypeError, ValueError, AttributeError, OverflowError):
        refused = True
    else:
        refused = False
    check("describe unverified mixed NumPy sample stays unsupported", refused, True)

# A new homogeneous missing-value sample must compute its statistics from
# exactly representable native values, avoiding fixed-width skew/quantile
# overflows and underflows, rather than just checking the final numbers.
for sample in (
    [np.float16("nan"), np.float16(1), np.float16(22000)],
    [np.float16("nan"), np.float16(50000), np.float16(60000)],
    [np.float32("nan"), np.float32(1e38), np.float32(2e38)],
    [np.float32("nan"), np.float32(1e20), np.float32(2e20), np.float32(4e20)],
    [np.float32("nan"), np.float32(1e-25), np.float32(2e-25), np.float32(4e-25)],
):
    check("describe newly filtered narrow dtype uses the lossless native statistics",
          tm.describe(sample), tm.describe([float(v) for v in sample[1:]]))

# longdouble can be identical to float64 on some systems. When it has extra
# precision, a newly filtered observation may not be silently downcast.
extended = np.longdouble("0.1")
if extended.as_integer_ratio() != float(extended).as_integer_ratio() and not isinstance(extended, float):
    try:
        tm.describe([np.longdouble("nan"), extended])
    except ValueError as exc:
        refused = "losslessly" in str(exc)
    else:
        refused = False
    check("describe refuses lossy normalization of extended precision", refused, True)

check("ols no variance", tm.ols([1, 1, 1], [1, 2, 3])["ok"], False)
check("infeasible LP reported", tm.solve_lp_max([1, 1], [[1, 1]], [-5])["ok"], False)

print("\nSensitivity + plotting")
sens = tm.sensitivity(lambda k: 100 * k ** 0.5, 1.0)
check("sensitivity rows", len(sens["rows"]), 5)
check("sensitivity all ordinary samples remain robust", sens["robust"], True)


def unavailable(p):
    if p >= 1:
        raise ValueError("synthetic sample failed")
    return 100.0


partial = tm.sensitivity(unavailable, 1.0)
check("sensitivity partial coverage never proves robustness", partial["robust"], False)
check("sensitivity retains spread of successful samples", partial["spread"], 0.0)
check("sensitivity retains callback diagnostics", sum("error" in r for r in partial["rows"]), 3)
for invalid in (None, "not numeric", [1], float("nan"), float("inf"), -float("inf")):
    result = tm.sensitivity(lambda p: invalid if p == 1 else 100.0, 1.0)
    row = result["rows"][2]
    check(f"sensitivity invalid sample {invalid!r}",
          (result["robust"] is False, result["spread"] == 0, row["value"] is None,
           bool(row.get("error"))), (True, True, True, True))

# A finite positive mean may exceed float range only in the intermediate
# sum. In that case the dimensionless spread test must still distinguish
# genuine stability from large changes.
check("sensitivity huge varying values not robust",
      tm.sensitivity(lambda p: 1e308 if p < 1 else 1.6e308, 1.0)["robust"], False)
check("sensitivity huge stable values robust",
      tm.sensitivity(lambda p: 1e308, 1.0)["robust"], True)
check("sensitivity smallest positive constant is stable",
      tm.sensitivity(lambda p: float.fromhex("0x0.0000000000001p-1022"), 1.0)["robust"], True)
check("sensitivity arbitrary-size integer constant stays stable",
      tm.sensitivity(lambda p: 10**400, 1.0)["robust"], True)
check("sensitivity strict twenty-percent boundary",
      tm.sensitivity(lambda p: p, 1.0, (9, 11))["robust"], False)
check("sensitivity one observation cannot certify robustness",
      tm.sensitivity(lambda p: 100, 1.0, (1.0,))["robust"], False)
check("sensitivity no observations cannot certify robustness",
      tm.sensitivity(lambda p: 100, 1.0, ())["robust"], False)
check("sensitivity nonpositive values not robust",
      tm.sensitivity(lambda p: -100.0, 1.0)["robust"], False)

# Real scalar types returned by NumPy callbacks are valid metrics, too.
numpy_result = tm.sensitivity(lambda p: np.float32(round(p) + 99), 1.0)
check("sensitivity NumPy float32 metric is retained",
      (numpy_result["robust"], numpy_result["spread"]), (True, 0.0))
wide_int = tm.sensitivity(lambda p: np.int64(9_000_000_000_000_000_000), 1.0)
check("sensitivity NumPy integer sum does not overflow",
      (wide_int["robust"], wide_int["spread"]), (True, 0))
p = tm.plot([0, 1, 2, 3], [0, 1, 4, 9], path=os.path.join(OUT_DIR, "fig.png"))
check("plot wrote a real png", os.path.exists(os.path.join(OUT_DIR, "fig.png")), True)
check("plot returned ascii fallback", bool(p["ascii"]), True)
check("ascii plot has rows", p["ascii"].count("\n") >= 8, True)
with tempfile.TemporaryDirectory() as temp:
    path = os.path.join(temp, "bar.png")
    labels, values = ("Région A", "Group B", "Région A"), [8, 21, 14]
    bar = tm.plot(labels, values, path=path, title="Counts", kind="bar")
    check("categorical bar returns success after saving PNG",
          bar.get("ok") and os.path.isfile(path), True)
    check("categorical bar ASCII uses the real heights and maps labels in order",
          bar["ascii"],
          tm.ascii_plot(range(3), values, title="Counts")
          + '\nCategories by x index: ["Région A", "Group B", "Région A"]')

# Scientific arrays must be plotted as the actual observations in the text
# summary, too. The PNG remains the same as for equivalent native samples.
with tempfile.TemporaryDirectory() as temp:
    from pathlib import Path
    native_x, native_y = [0, 1, 2], [8, 21, 14]
    for kind in ("line", "scatter", "bar"):
        path = os.path.join(temp, f"{kind}-native.png")
        native_result = tm.plot(native_x, native_y, path=path, title="Counts", kind=kind)
        for dtype in (np.int8, np.int64, np.uint64, np.float16, np.float32):
            typed_path = os.path.join(temp, f"{kind}-{dtype.__name__}.png")
            typed_result = tm.plot(native_x, np.array(native_y, dtype=dtype),
                                   path=typed_path, title="Counts", kind=kind)
            check(f"{kind} {dtype.__name__} ASCII matches native observations",
                  typed_result["ascii"], native_result["ascii"])
            check(f"{kind} {dtype.__name__} PNG matches native observations",
                  typed_result["ok"] and Path(typed_path).read_bytes() == Path(path).read_bytes(),
                  True)
        values = np.array([-0., 3., 2.], dtype=np.float32)
        result = tm.plot([0., 1., 2.], values, path=os.path.join(temp, "signed-zero.png"),
                         kind=kind)
        check(f"{kind} canonical float x positions and signed zero",
              result["ascii"], tm.ascii_plot([0., 1., 2.], values.tolist()))
    # Promoting both axes avoids fixed-width NumPy subtraction overflow.
    for kind in ("line", "scatter"):
        xs = np.array([-128, 0, 127], dtype=np.int8)
        ys = np.array([-120, 100, 120], dtype=np.int8)
        result = tm.plot(xs, ys, path=os.path.join(temp, "narrow.png"), kind=kind)
        check(f"{kind} narrow signed coordinate range",
              result["ascii"], tm.ascii_plot(xs.tolist(), ys.tolist()))
        xs = np.array([-60000, 1, 60000], dtype=np.float16)
        ys = np.array([60000, -60000, 100], dtype=np.float16)
        result = tm.plot(xs, ys, path=os.path.join(temp, "narrow.png"), kind=kind)
        check(f"{kind} narrow float coordinate range",
              result["ascii"], tm.ascii_plot(xs.tolist(), ys.tolist()))
    # Do not return a plausible but fabricated chart if a numeric sample
    # cannot be represented faithfully by the current ASCII renderer.
    unavailable = "[ascii_plot] numeric observations outside supported ASCII range"
    from fractions import Fraction
    for label, xs, ys, kind in (
        ("nonfinite", native_x, np.array([1, np.nan, 3], dtype=np.float32), "line"),
        ("nonlossless", native_x, [Fraction(1, 3), Fraction(1, 2), Fraction(2, 3)], "line"),
        ("constant huge", native_x, np.array([1e25] * 3, dtype=np.float32), "line"),
        ("collapsed y label", native_x, [np.int64(2**63 - i) for i in (5, 4, 1)], "line"),
        ("lower axis lost", native_x, np.array([1, 1e30, 10], dtype=np.float32), "scatter"),
        ("label too wide", native_x, [Fraction(-2**400), Fraction(0), Fraction(2**400)], "line"),
        ("intermediate label cancellation", native_x,
         [Fraction(-2 * 8750886544757.01), Fraction(0), Fraction(8750886544757.01)], "line"),
        ("native bar x mismatch", [0, 10, 20], native_y, "bar"),
        ("native incomplete bar x", [0, 1], native_y, "bar"),
        ("bar x mismatch", [0, 10, 20], np.array(native_y, dtype=np.int64), "bar"),
        ("incomplete bar x", [0, 1], np.array(native_y, dtype=np.int64), "bar"),
    ):
        path = os.path.join(temp, "unavailable.png")
        result = tm.plot(xs, ys, path=path, kind=kind)
        check(f"{label} preserves the PNG, refuses an inaccurate ASCII summary",
              (result["ok"], os.path.isfile(path), result["ascii"]),
              (True, True, unavailable))
    # Extended precision varies by platform; only lossless values are
    # accepted, without replacing unlike values with indices.
    for text_values in (["0.25", "0.5", "2.75"], ["0.1", "1.2", "1.4"]):
        ys = np.array(text_values, dtype=np.longdouble)
        exact = all(v.as_integer_ratio() == float(v).as_integer_ratio() for v in ys)
        expected = tm.ascii_plot(native_x, list(map(float, ys))) if exact else unavailable
        result = tm.plot(native_x, ys, path=os.path.join(temp, "wide.png"))
        check("extended float conversion is lossless or explicitly unavailable",
              result["ascii"], expected)

print(f"\n{PASS} passed, {FAIL} failed")
sys.exit(1 if FAIL else 0)
