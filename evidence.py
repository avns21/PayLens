"""A synthetic checkout, observed through separate read-only API endpoints."""
from random import Random
from paylens import CASES, Event, investigate


def generate(seed=42, count=50):
    rng = Random(seed)
    fixtures = list(CASES.values()) + [
        [(100, "gateway", "captured", "c1"), (200, "order", "paid", "o1")],
        [(3000, "merchant", "timeout", "req1")],
    ]
    records = dict(CASES)
    for n in range(count):
        rows = rng.choice(fixtures)
        offset = rng.randrange(100)
        records[f"TX-{200+n}"] = [
            (t + offset + rng.randrange(10), source, action, f"{ref}-{n}")
            for t, source, action, ref in rows
        ]
    return records


RECORDS = generate()


def evidence(tx, source):
    rows = sorted(RECORDS[tx])
    return [dict(id=f"E{i}", ms=t, source=s, action=a, ref=r)
            for i, (t, s, a, r) in enumerate(rows, 1) if s == source]


def baseline(tx):
    result = investigate(Event(*row) for row in RECORDS[tx])
    for row in result["timeline"]:
        row["id"] = f'E{row["id"]}'
    for finding in result["findings"]:
        finding["evidence"] = [f"E{i}" for i in finding["evidence"]]
    return result
