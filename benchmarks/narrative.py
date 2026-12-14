"""Longer English math statements. Answers use separate exact calculations."""
import math
import random
from fractions import Fraction


def narrative(seed=918273, rounds=8):
    rng = random.Random(seed)
    tasks = []
    for _ in range(rounds):
        a, b, c = sorted(rng.sample(range(3, 13), 3))
        p, q = sorted(rng.sample([7, 11, 13, 17, 19, 23, 29, 31, 37, 41], 2))
        n = rng.randint(45, 91)
        k = rng.randint(3, 8)
        m = rng.randint(12, 21)

        def add(text, answer):
            if isinstance(answer, Fraction):
                text += " Write the result as a reduced fraction u/v, and report u + v."
                answer = answer.numerator + answer.denominator
            assert type(answer) is int
            tasks.append((text, answer))

        add(
            f"A school reserved a coach and bought entrance tickets for a museum visit. A group of {n} students and {k} staff were due to attend. Each student paid the school {b+q} dollars and the staff paid nothing. The coach costs {q*m} dollars regardless of attendance. The museum charges {a} dollars per student and {b} dollars per staff member who actually arrives. Exactly {a} students withdrew and each received a refund of {q} dollars. Everybody else attended. How many dollars does the school have left from the original payments after it pays for the coach, tickets, and refunds?",
            n * (b + q) - q * m - a * (n - a) - b * k - a * q,
        )
        add(
            f"A board has {k} distinct positions, each labeled with a different letter. A player starts by putting a single counter on the position labeled A. At each move the player is free to transfer the counter to any position except the one currently occupied. A record contains the sequence of labels visited, including the starting and ending labels. How many different records are possible if the counter must return to A after exactly {c} moves, with any number of intermediate visits to A permitted?",
            ((k - 1) ** c + (k - 1) * (-1) ** c) // k,
        )
        add(
            f"An urn has {a} red counters, {b} green counters and {c} yellow counters, each distinguishable and equally likely to be picked. The counters are thoroughly mixed. A person draws two of them one after the other, without replacing the first. She tells us truthfully that at least one of the two counters was red. Conditional on exactly this information, what is the probability that the other counter was green?",
            Fraction(a * b, math.comb(a + b + c, 2) - math.comb(b + c, 2)),
        )
        add(
            f"A circular table has {b} seats, numbered consecutively from 1 through {b} in clockwise order. There are exactly {b} different guests, among them two sisters. First, all guests take their places, one per seat. A seating is considered different if any guest occupies a different numbered seat, even if one arrangement is obtained by rotating or reflecting another. How many of the seatings have the sisters seated next to each other?",
            2 * b * math.factorial(b - 2),
        )
        add(
            f"Two bells at a railway station ring at fixed intervals, one every {p} minutes and the other every {q} minutes. Neither bell ever skips a scheduled ring. The first bell rings {a} minutes after the station opens and then continues at its regular interval. The second bell first rings {b} minutes after the station opens. How many minutes after opening is the first time the bells ring simultaneously?",
            next(i for i in range(b, b + p * q + 1) if (i - a) % p == (i - b) % q == 0),
        )
        add(
            f"An empty tank can hold more than {n+q} liters. A chemist pours in {n} liters of a solution containing {c} grams of salt per liter and {q} liters of a solution containing {k} grams of salt per liter. After mixing thoroughly, the chemist removes exactly {p} liters of the mixture. Nothing has evaporated and no additional salt has been added. What is the number of grams of salt still in the tank?",
            Fraction((n * c + q * k) * (n + q - p), n + q),
        )
    rng.shuffle(tasks)
    return tasks
