"""Reconstruct four deterministic, self-authored math sets without model dependencies."""

import hashlib
import json
from pathlib import Path
from random import Random

from .challenge import challenge
from .composed import generate
from .fresh import holdout
from .hard import advanced
from .narrative import narrative
from .olympic import olympic

# Each digest includes category, question, reference integer and row order.
DIGESTS = {
    "mixed-140": "6a1a8a9652f3251e1d8e33e1a2916ac1973949728253d35ca0c0b4424006f98d",
    "mixed-240": "edc6d23f136617e9d6230c43145d2c91ca4576736c68942109f40020e5125f91",
    "composed-150": "4087e99dca6df1bda0ebc99c0b040757b35f59afca708fb1b2b035aff71df2eb",
    "composed-180": "14fcd1542e899e680c98e0d385bf4211de2ffcbab936771c1abbd84106baa589",
}


def mixed(spec):
    # The indices preserve de-duplication against earlier, discarded practice
    # sets. They only select exercises and are never passed to the service.
    families = (challenge, advanced, olympic, narrative, holdout)
    seed = spec["seed"]
    rows = []
    for i, (make, indices) in enumerate(zip(families, spec["indices"], strict=True)):
        pool = make(seed + i, rounds=30)
        rows.extend((i, *pool[j]) for j in indices)
    Random(seed).shuffle(rows)
    return rows


def fingerprint(rows):
    data = json.dumps(rows, ensure_ascii=False, separators=(",", ":")).encode()
    return hashlib.sha256(data).hexdigest()


def suites():
    selections = json.loads(Path(__file__).with_name("selection.json").read_text())
    result = {key: mixed(spec) for key, spec in selections.items()}
    primary = generate(492615, n=12)
    result["composed-150"] = generate(14510, n=10, skip={p for _, p, _ in primary})
    result["composed-180"] = primary
    if set(result) != set(DIGESTS):
        raise ValueError("Unexpected benchmark selection")
    for key, digest in DIGESTS.items():
        if fingerprint(result[key]) != digest:
            raise ValueError(
                f"{key} differs from the reference. Check the generators and Python version."
            )
    if len({p for rows in result.values() for _, p, _ in rows}) != 710:
        raise ValueError("Expected 710 different questions")
    return result
