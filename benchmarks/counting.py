"""Reference formulas for the synthetic combinatorics and algebra exercises."""
from math import comb, factorial, gcd


def per(n, k):
    return sum((-1) ** (k - j) * comb(k, j) * j * (j - 1) ** (n - 1) for j in range(1, k + 1))


def fence(n, b):
    # Count bridges inside an interval by subtracting those that miss an end.
    def bounded(lo, hi):
        p = {0: 1}
        for _ in range(n):
            p = {x: p.get(x - 1, 0) + p.get(x + 1, 0) for x in range(lo, hi + 1)}
        return p[0]

    return bounded(-b, b) - 2 * bounded(1 - b, b) + bounded(1 - b, b - 1)


def necklaces(n, k):
    # Rotations of order n/g have g orbits of equal size.
    def fixed(i):
        g = gcd(n, i)
        return 0 if (k * g) % n else comb(g, k * g // n)

    return sum(fixed(i) for i in range(n)) // n


def basepal(radix, d):
    return sum(
        ((radix**5 + 1) * i + (radix**4 + radix) * j + (radix**3 + radix**2) * k) % d == 0
        for i in range(1, radix)
        for j in range(radix)
        for k in range(radix)
    )


def cycles(n, minimum):
    # No short cycles. Cut out the cycle containing the first element.
    f = [1]
    for size in range(1, n + 1):
        f.append(
            sum(
                comb(size - 1, r - 1) * factorial(r - 1) * f[size - r]
                for r in range(minimum, size + 1)
            )
        )
    return f[-1]


def csum(a, b, c, k):
    s = [3, a, a * a - 2 * b]
    for i in range(3, k + 1):
        s.append(a * s[-1] - b * s[-2] + c * s[-3])
    return s[k]


def interior(p, q, u, v):
    area = abs(p * v - q * u)
    return 1 + (area - gcd(p, q) - gcd(u, v) - gcd(p - u, q - v)) // 2


def coeff(n, a, b, r):
    return sum(
        comb(n, j) * comb(n - j, r - 3 * j) * a ** (r - 3 * j) * b**j
        for j in range(r // 3 + 1)
        if n - j >= r - 3 * j
    )


def frac(f):
    return f.numerator + f.denominator
