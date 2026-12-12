"""Exact integer Racah arithmetic for SU(2) Clebsch-Gordan and Wigner 6j symbols."""

from __future__ import annotations

import functools
from decimal import Context, Decimal
from math import factorial, lcm, prod


@functools.lru_cache(maxsize=1024, typed=True)
def wigner_6j(a: int, b: int, c: int, d: int, e: int, f: int) -> float:
    """Wigner 6j symbol with rows ``(a, b, c)`` and ``(d, e, f)`` for integer O(3) degrees.

    Returns ``0.0`` when any triangle condition fails. Uses exact integer Racah summation
    and 40-digit Decimal square-root conversion to prevent float64 underflow/overflow.
    """
    degrees = (a, b, c, d, e, f)
    if any(not isinstance(j, int) or isinstance(j, bool) for j in degrees):
        raise TypeError("Wigner 6j degrees must be integers")
    if min(degrees) < 0:
        raise ValueError("Wigner 6j degrees must be nonnegative")

    triangles = ((a, b, c), (a, e, f), (d, b, f), (d, e, c))
    lower = tuple(map(sum, triangles))
    upper = (a + b + d + e, a + c + d + f, b + c + e + f)
    numerator = denominator = 1
    for triangle, perimeter in zip(triangles, lower):
        if 2 * max(triangle) > perimeter:
            return 0.0
        numerator *= prod(factorial(perimeter - 2 * j) for j in triangle)
        denominator *= factorial(perimeter + 1)

    total = 0
    for z in range(max(lower), min(upper) + 1):
        divisor = prod(factorial(z - bound) for bound in lower) * prod(factorial(bound - z) for bound in upper)
        term = factorial(z + 1) // divisor
        total += -term if z % 2 else term

    ctx = Context(prec=40)
    square = ctx.divide(Decimal(numerator * total**2), Decimal(denominator))
    magnitude = float(ctx.sqrt(square))
    return -magnitude if total < 0 else magnitude


def racah_cg_coeff(tj1: int, tm1: int, tj2: int, tm2: int, tj3: int, tm3: int) -> float:
    """Exact Racah Clebsch-Gordan coefficient using doubled spin integers ``(2j, 2m)``."""
    if tm1 + tm2 != tm3:
        return 0.0
    if not (abs(tj1 - tj2) <= tj3 <= tj1 + tj2) or (tj1 + tj2 - tj3) % 2 != 0:
        return 0.0
    if abs(tm1) > tj1 or abs(tm2) > tj2 or abs(tm3) > tj3:
        return 0.0

    t1 = (tj1 + tj2 - tj3) // 2
    t2 = (tj1 - tj2 + tj3) // 2
    t3 = (-tj1 + tj2 + tj3) // 2
    t4 = (tj1 + tj2 + tj3) // 2 + 1

    a1, b1 = (tj1 + tm1) // 2, (tj1 - tm1) // 2
    a2, b2 = (tj2 + tm2) // 2, (tj2 - tm2) // 2
    a3, b3 = (tj3 + tm3) // 2, (tj3 - tm3) // 2

    pref_num = (
        (tj3 + 1)
        * factorial(t1)
        * factorial(t2)
        * factorial(t3)
        * factorial(a1)
        * factorial(b1)
        * factorial(a2)
        * factorial(b2)
        * factorial(a3)
        * factorial(b3)
    )
    pref_den = factorial(t4)

    k_min = max(0, (tj2 - tj3 - tm1) // 2, (tj1 - tj3 + tm2) // 2)
    k_max = min(t1, b1, a2)

    denoms = [
        factorial(k)
        * factorial(t1 - k)
        * factorial(b1 - k)
        * factorial(a2 - k)
        * factorial((tj3 - tj2 + tm1) // 2 + k)
        * factorial((tj3 - tj1 - tm2) // 2 + k)
        for k in range(k_min, k_max + 1)
    ]
    common_d = 1
    for d in denoms:
        common_d = lcm(common_d, d)

    num_sum = 0
    for idx, k in enumerate(range(k_min, k_max + 1)):
        term = common_d // denoms[idx]
        num_sum += -term if (k % 2) else term

    if num_sum == 0:
        return 0.0

    ctx = Context(prec=50)
    sq = ctx.divide(Decimal(pref_num * (num_sum**2)), Decimal(pref_den * (common_d**2)))
    val = float(ctx.sqrt(sq))
    return -val if num_sum < 0 else val
