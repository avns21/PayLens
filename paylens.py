"""Synthetic payment evidence and a deterministic triage baseline."""
import argparse
import json
from collections import defaultdict
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class Event:
    ms: int
    source: str
    action: str
    ref: str


# Relative timestamps in milliseconds. References identify distinct provider objects.
CASES = {
    "TX-101": [(3000, "merchant", "timeout", "req1"),
               (4200, "gateway", "authorized", "a1")],
    "TX-102": [(250, "gateway", "captured", "c1"),
               (600, "gateway", "captured", "c2")],
    "TX-103": [(220, "gateway", "authorized", "a1"),
               (480, "gateway", "capture_failed", "a1")],
    "TX-104": [(250, "gateway", "captured", "c1"),
               (420, "webhook", "delivery_failed", "w1"),
               (3000, "order", "pending", "o1")],
    "TX-105": [(250, "gateway", "captured", "c1"),
               (350, "webhook", "received", "w1"),
               (850, "webhook", "received", "w1")],
}


def investigate(events):
    timeline = sorted(events, key=lambda event: event.ms)
    index = defaultdict(list)
    for i, event in enumerate(timeline, 1):
        index[event.source, event.action].append(i)

    findings = []

    def record(code, ids, check):
        findings.append(dict(code=code, evidence=sorted(set(ids)), next_check=check))

    def event(i):
        return timeline[i - 1]

    captures = index["gateway", "captured"]
    if len({event(i).ref for i in captures}) > 1:
        record("multiple_captures", captures, "Compare capture amounts against the order and any split shipments.")
    for i in index["gateway", "authorized"]:
        for j in index["merchant", "timeout"]:
            if event(j).ms < event(i).ms:
                record("late_authorization", [i, j], "Check the current capture state before any retry.")
        for j in index["gateway", "capture_failed"]:
            if event(j).ref == event(i).ref and event(j).ms > event(i).ms:
                record("capture_failure", [i, j], "Check subsequent capture attempts for this authorization.")
    for i in index["webhook", "delivery_failed"]:
        for j in index["order", "pending"]:
            prior = [k for k in captures if event(k).ms <= event(i).ms]
            if prior and event(j).ms > event(i).ms:
                record("delivery_gap", prior + [i, j], "Compare webhook retries and order consumer logs.")
    seen = {}
    for i in index["webhook", "received"]:
        ref = event(i).ref
        if ref in seen:
            record("repeated_webhook", [seen[ref], i], "Verify consumer deduplication before inferring a duplicate charge.")
        seen[ref] = i
    return {"timeline": [dict(id=i, **asdict(e)) for i, e in enumerate(timeline, 1)],
            "findings": findings, "status": "review" if findings else "inconclusive"}


def report(tx):
    return {"transaction": tx, **investigate(Event(*row) for row in CASES[tx])}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("transaction", choices=CASES)
    print(json.dumps(report(parser.parse_args().transaction), indent=2))
