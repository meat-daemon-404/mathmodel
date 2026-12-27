"""Fallbacks on a machine with NO optional dependencies.

CI runs this in a stdlib-only environment. It exists because "graceful
degradation" is the kind of claim that is true in a docstring and false in code:
if the pure-simplex path or the ASCII-plot path has a bug, only an interpreter
without scipy will find it -- a machine WITH scipy never takes those branches.

Run directly (assumes scipy/matplotlib are absent):
    python tests/check_no_scipy.py
"""
from __future__ import annotations

import math
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "engine"))

for blocked in ("scipy", "numpy", "matplotlib", "pandas", "sympy"):
    sys.modules[blocked] = None  # type: ignore[assignment]

import tools_modelling as tm  # noqa: E402

fails = []


def want(label, cond, detail=""):
    print(("  ok   " if cond else "  FAIL ") + label + (f"  {detail}" if not cond else ""))
    if not cond:
        fails.append(label)


try:
    import scipy  # noqa: F401
    print("  SKIP scipy is importable; this check only means something without it")
    sys.exit(0)
except ImportError:
    pass

r = tm.solve_lp_max([3, 4], [[2, 1], [1, 3], [1, 1]], [100, 90, 60])
want("pure simplex is used", str(r.get("solver", "")).startswith("simplex"), r.get("solver"))
want("optimum still correct", r.get("max_objective") == 190.0, r.get("max_objective"))
want("x still correct", r.get("x") == [42.0, 16.0], r.get("x"))
want("shadow prices still present", r.get("marginals") == [1.0, 1.0, 0.0], r.get("marginals"))

ip = tm.solve_lp([1], [[2]], [3], bounds=[(.7, 2)], integrality=[1])
want("enumeration rounds lower bound up", ip.get("x") == [1], ip)
ip = tm.solve_lp([-1], bounds=(-3, -.1), integrality=1)
want("enumeration rounds negative upper bound down", ip.get("x") == [-1], ip)
ip = tm.solve_lp([-1, -1], Aeq=[[1, 1]], beq=[1], bounds=(0, 2), integrality=1)
want("bounded integer equality retained", ip.get("fun") == -1, ip)
want("no invented upper bound", not tm.solve_lp([-1], integrality=[1])["ok"])
want("no mixed relaxation", not tm.solve_lp([-1, -1], [[1, 1]], [3], integrality=[1, 0])["ok"])
for mode in (2, 3):
    want(f"no silent semi-variable relaxation (mode {mode})",
         not tm.solve_lp([1], bounds=(-3.5, -2), integrality=mode)["ok"])
want("no dropped equality", not tm.solve_lp([-1], [[1]], [3], Aeq=[[1]], beq=[1])["ok"])
want("no free variable clamping", not tm.solve_lp([1], [[-1]], [1], bounds=[(None, None)])["ok"])

sp = tm.shadow_price_analysis([3, 4], [[2, 1], [1, 3], [1, 1]], [100, 90, 60], 0, 10)
want("scope guard works without scipy",
     sp.get("naive_product_is_wrong") and sp.get("realised_gain") == 5.0,
     f"{sp.get('realised_gain')}/{sp.get('naive_product')}")

p = tm.plot([0, 1, 2, 3], [0, 1, 4, 9], path=os.path.join(HERE, "out", "no.png"))
want("plot degrades to ASCII instead of crashing", p.get("ok") is False and bool(p.get("ascii")))
want("ASCII chart has axes", p.get("ascii", "").count("|") > 8)
with tempfile.TemporaryDirectory() as temp:
    path = os.path.join(temp, "bar.png")
    labels, values = ["北区", "South", "北区"], [8, 21, 14]
    bar = tm.plot(labels, values, path=path, title="Counts", kind="bar")
    want("categorical bar fallback still reports no PNG",
         bar.get("ok") is False and bar.get("why") == "matplotlib not installed"
         and not os.path.exists(path))
    want("categorical bar fallback keeps the heights and ordered Unicode labels",
         bar.get("ascii") == tm.ascii_plot(range(3), values, title="Counts [x vs y]")
         + '\nCategories by x index: ["北区", "South", "北区"]')
    mismatch = tm.plot(labels, values[:2], path=path, kind="bar")
    want("categorical bar refuses an incomplete label/value pairing",
         mismatch == {"ok": False, "why": "bar labels and values must have equal lengths"}
         and not os.path.exists(path))
    def values_until_exhausted_x():
        yield from values
        raise AssertionError("fallback pulled y after x ended")
    streamed = tm.plot(iter([0, 1, 2]), values_until_exhausted_x(), path=path,
                       title="Stream", kind="bar")
    want("numeric iterator fallback does not pull extra values",
         streamed.get("ascii") == tm.ascii_plot([0, 1, 2], values, title="Stream [x vs y]")
         and not os.path.exists(path))

want("describe works stdlib-only", tm.describe([1, 2, 3, 4])["iqr"] == 1.5)
want("describe missing native observations in one-shot input",
     tm.describe(iter([1, None, float("nan"), 3])) == tm.describe([1, 3]))
partial = tm.sensitivity(lambda p: 100 if p < 1 else None, 1.0)
want("sensitivity does not certify incomplete stdlib samples",
     partial["robust"] is False and partial["spread"] == 0)
# Unsupported arbitrary-precision Real callbacks must be reported as
# unavailable rather than inducing an exception during mixed arithmetic.
from fractions import Fraction
for unavailable_real in (Fraction(10**400), Fraction(1, 3)):
    partial = tm.sensitivity(lambda p: unavailable_real if p == 1 else 1.0, 1.0)
    want(f"sensitivity refuses nonrepresentable scalar ({type(unavailable_real).__name__})",
         partial["robust"] is False and partial["spread"] == 0
         and partial["rows"][2]["value"] is None and bool(partial["rows"][2].get("error")))
mixed_extremes = tm.sensitivity(lambda p: 10**400 if p == 1 else 1.0, 1.0)
want("sensitivity mixed out-of-range subtraction cannot certify robustness",
     mixed_extremes["robust"] is False and mixed_extremes["spread"] is None
     and all("error" not in row for row in mixed_extremes["rows"]))

# For overflow/underflow fallback only, preserve the strict mathematical
# boundary rather than comparing rounded, normalised floating-point ratios.
def robustness(values):
    return tm.sensitivity(lambda i: values[i], 1, range(len(values)))["robust"]

huge = 10**400
for shift, expected in ((-1, True), (0, False), (1, False)):
    want(f"sensitivity huge integer boundary {shift:+d}",
         robustness([9 * huge, 11 * huge + shift]) is expected)
scale = math.ldexp(1.0, 1020)
lo, hi = 9 * scale, 11 * scale
for label, value, expected in (("below", math.nextafter(hi, -math.inf), True),
                               ("equal", hi, False),
                               ("above", math.nextafter(hi, math.inf), False)):
    want(f"sensitivity overflowed float sum strict boundary {label}",
         robustness([lo, value]) is expected)
for shift, expected in ((-1, False), (0, False), (1, True)):
    want(f"sensitivity mixed int/float overflow boundary {shift:+d}",
         robustness([int(lo) + shift, hi]) is expected)
tiny = math.nextafter(0.0, 1.0)
want("sensitivity underflowed positive constant remains robust",
     robustness([tiny, tiny]))
want("sensitivity underflowed varying tiny samples are not robust",
     robustness([tiny, 2 * tiny]) is False)

want("rk4 works stdlib-only", abs(tm.rk4(lambda t, y: [-y[0]], [1.0], 0, 1, 100)[-1][1][0] - 0.3678794) < 1e-4)

print(f"\n{'PASS' if not fails else 'FAIL'}: {len(fails)} problem(s)")
sys.exit(1 if fails else 0)
