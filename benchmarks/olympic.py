"""Parameterized, self-authored short proofs and exact-integer checks."""
from math import comb, gcd, isqrt, prod
from fractions import Fraction
import random


def olympic(seed=47164, rounds=4):
    rng = random.Random(seed)
    tasks = []
    for _ in range(rounds):

        def add(q, value):
            if isinstance(value, Fraction):
                q += " In lowest terms the answer is a/b. Give a+b."
                value = value.numerator + value.denominator
            assert type(value) is int
            tasks.append((q, value))

        a, b, c = sorted(rng.sample(range(2, 14), 3))
        n = rng.randint(22, 89)
        p, q = sorted(rng.sample((13, 17, 19, 23, 29, 31, 37, 41), 2))
        t = rng.randint(4, 13)
        k = rng.randint(3, 8)
        r = rng.randint(1, k - 1)
        m = rng.randint(11, 27)
        add(f"If x is real and x + 1/x = {c}, find x^4 + 1/x^4.", (c * c - 2) ** 2 - 2)
        add(
            f"Find the remainder of 1! + 2! + 3! + ... + {n+q}! on division by {p}.",
            sum(prod(range(1, i + 1)) for i in range(1, p)) % p,
        )
        add(
            f"How many positive integers divide {p}^{b} * {q}^{c}, but divide neither {p}^{b} nor {q}^{c}?",
            b * c,
        )
        add(
            f"Given real x,y with (x-{a})^2+(y-{b})^2 = {t*t}, what is the largest possible value of 3x-4y?",
            3 * a - 4 * b + 5 * t,
        )
        add(
            f"What is the sum of the greatest common divisors gcd(i,{p*q}) as i ranges from 1 to {p*q}?",
            sum(gcd(i, p * q) for i in range(1, p * q + 1)),
        )
        add(
            f"The sequence has first term {a}, and each following term is {k} times its predecessor plus {r}. Find term number {t}, modulo {p}.",
            (a * k ** (t - 1) + r * (k ** (t - 1) - 1) // (k - 1)) % p,
        )
        add(
            f"How many {m}-digit numbers composed only of the digits 1 and 2 have exactly {k} occurrences of 2, with no two adjacent?",
            comb(m - k + 1, k),
        )
        add(
            f"For an equilateral triangle with side {2*t}, a point inside it has perpendicular distances x,y,z to the sides. Compute (x+y+z)^2.",
            3 * t * t,
        )
        add(
            f"Two lines y={a}x+{n} and y={b}x+{m} meet at (u,v). Find {b-a} times (u+v).",
            (n - m) * (1 + a) + n * (b - a),
        )
        add(
            f"Find the sum of the squares of the distinct real roots of |x^2-{c*c}|={a}.", 4 * c * c
        )
        add(
            f"Let S be a uniformly chosen subset of size {k} of the set 1,2,...,{m}. Find the expected value of the sum of the elements of S.",
            Fraction(k * (m + 1), 2),
        )
        add(
            f"Let z run through all complex roots of z^{m}=1. Compute the sum, over these z, of z^{m*k}+z^{m+r}+z^{m-r}.",
            m,
        )
        add(
            f"What is the smallest integer x strictly greater than 1 whose square is congruent to 1 modulo {p*q}?",
            next(i for i in range(2, p * q + 1) if i * i % (p * q) == 1),
        )
        add(
            f"A box contains cards numbered from 1 to {n}. Two are picked uniformly without replacement. What is the probability the larger card is numbered {t}?",
            Fraction(t - 1, comb(n, 2)),
        )
        add(
            f"Find the sum of all integers d for which the quadratic x^2-{2*b}x+d has two distinct positive integer roots.",
            sum(i * (2 * b - i) for i in range(1, b)),
        )
        add(
            f"Evaluate the sum of 1/(j(j+{a})) over integers j from 1 to {n}.",
            sum(Fraction(1, j * (j + a)) for j in range(1, n + 1)),
        )
        add(
            f"A sequence of integers satisfies A(1)={t}, A(2)={n} and A(j+2)=A(j+1)-A(j) for all positive j. Evaluate A({n*p}).",
            [t, n, n - t, -t, -n, t - n][(n * p - 1) % 6],
        )
        add(
            f"Evaluate (1-1/2^2)(1-1/3^2)...(1-1/{m}^2).",
            prod(1 - Fraction(1, j * j) for j in range(2, m + 1)),
        )
        add(
            f"Let P(x)=(x^2+{b}x+{a})^{k}. Compute the sum of the coefficients of the even powers of x, including the constant term.",
            ((1 + a + b) ** k + (1 + a - b) ** k) // 2,
        )
        add(
            f"On a circle {m} distinct points are marked and every chord joining two marked points is drawn. If no three chords meet at any point inside the circle, how many regions inside the circle are formed?",
            1 + comb(m, 2) + comb(m, 4),
        )
        add(
            f"For positive integers i no greater than {q*q-1}, how many satisfy floor(sqrt(i)) = {p}?",
            2 * p + 1,
        )
        add(
            f"Count the number of distinct ways to tile a 2 by {m} rectangle using 1 by 2 dominoes. Rotations of individual tiles are permitted.",
            sum(comb(m - j, j) for j in range(m // 2 + 1)),
        )
        add(f"Let f(x)=x^2+{a}x+{b}. What is the sum of all real x for which f(x)={n+c*b}?", -a)
        add(
            f"How many positive integers at most {p}^3 are divisible by {p} but are not perfect squares?",
            p * p - isqrt(p),
        )
    rng.shuffle(tasks)
    return tasks
