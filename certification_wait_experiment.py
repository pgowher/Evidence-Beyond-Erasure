"""Measure both causal certification gates on the signed HTGL reference backend.

Default (stored results): python certification_wait_experiment.py
Networked validators (see networked_quorum.py for starting them):
    python certification_wait_experiment.py --backend networked --keys runs/networked/keys \
        --endpoints 127.0.0.1:7400,127.0.0.1:7401,127.0.0.1:7402,127.0.0.1:7403 --tag net_loopback
"""

import argparse
import heapq
import itertools
import json
import platform
import sqlite3
import tempfile
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

import simUp as sim


RESULTS = Path(__file__).resolve().parent / "paper_results"
SEED = 20261111
CASES = 96
REPLICATIONS = 6
ARRIVALS_PER_SECOND = 80
BATCH_CAPACITY = 32
WINDOWS_MS = (25, 100)
INTENT_DELAYS_MS = (5, 70)
NS_PER_MS = 1_000_000
BACKEND = {"kind": "local", "keys": None, "endpoints": [], "timeout": 2.0}


def make_backend(path):
    """Return identities, trust registry and ledger for the selected backend."""
    if BACKEND["kind"] == "local":
        origin = sim.SigningIdentity.generate("gate-origin", "origin")
        authority = sim.SigningIdentity.generate("gate-authority", "authority")
        custodian = sim.SigningIdentity.generate("gate-custodian", "custodian")
        signer = sim.SigningIdentity.generate("gate-anchor", "anchor")
        validators = tuple(sim.SigningIdentity.generate(f"gate-v{i}", "validator") for i in range(4))
        trust = sim.TrustRegistry(
            (origin, authority, custodian, signer, *validators), sim.reference_id("gate-ledger")
        )
        ledger = sim.QuorumAnchorLedger(path / "anchors.sqlite", signer, validators, trust)
        return origin, authority, custodian, signer, trust, ledger
    import networked_quorum as net

    keys = BACKEND["keys"]
    origin = net.load_identity(keys, "net-origin")
    authority = net.load_identity(keys, "net-authority")
    custodian = net.load_identity(keys, "net-custodian")
    signer = net.load_identity(keys, "net-anchor")
    trust = net.load_trust(keys)
    ledger = net.NetworkedQuorumLedger(
        path / "anchors.sqlite", signer, trust, BACKEND["endpoints"], timeout=BACKEND["timeout"]
    )
    return origin, authority, custodian, signer, trust, ledger


def measure_run(replication, window_ms, path):
    rng = np.random.default_rng(np.random.SeedSequence([SEED, replication]))
    arrivals = np.cumsum(rng.exponential(1e9 / ARRIVALS_PER_SECOND, CASES)).astype(np.int64)
    intent_delays = rng.permutation(np.resize(INTENT_DELAYS_MS, CASES))

    origin, authority, custodian, signer, trust, ledger = make_backend(path)
    store = sim.ErasableApplicationStore(path / "application.sqlite")
    verifier = sim.EvidenceVerifier(trust)
    now = time.perf_counter_ns
    start = now()
    epoch_ms = time.time_ns() // NS_PER_MS
    window_ns = window_ms * NS_PER_MS
    cases = [{} for _ in range(CASES)]
    pending = defaultdict(list)
    events = []
    serial = itertools.count()
    ordinal = itertools.count()

    def signed_time(tick):
        return epoch_ms + (tick - start) // NS_PER_MS

    def schedule(tick, kind, item):
        heapq.heappush(events, (tick, next(serial), kind, item))

    def enqueue(stream, index, ready):
        close = start + ((ready - start) // window_ns + 1) * window_ns
        key = (stream, close)
        if not pending[key]:
            schedule(close, "flush", key)
        pending[key].append(index)

    def record_origin(index, offered):
        case = cases[index]
        metadata = sim.EvidenceMetadata(
            sim.reference_id(f"gate-event-{index}"), sim.reference_id("gate-tenant"), 1,
            (origin.identity,), sim.reference_id(f"gate-resource-{index}"),
            sim.reference_id("gate-policy"), signed_time(now()), index,
        )
        commitment = store.put(metadata.event_id, f"synthetic case {index}".encode())
        leaf = sim.structured_leaf(metadata, commitment)
        signature = origin.sign(sim.DOMAIN_ORIGIN_SIGNATURE, metadata.encode() + commitment + leaf)
        ready = now()
        case.update(
            metadata=metadata, commitment=commitment, origin_leaf=leaf, origin_signature=signature,
            offered=offered, origin_ready=ready, intent=ready + int(intent_delays[index]) * NS_PER_MS,
        )
        enqueue("origin", index, ready)

    def authorize(index):
        case = cases[index]
        m = case["metadata"]
        issued = signed_time(now())
        request = sim.ErasureRequest(
            sim.reference_id(f"gate-request-{index}"), m.tenant_id, m.event_id, case["origin_leaf"],
            m.resource_id, m.policy_id, authority.identity, (custodian.identity,), 7, issued, issued + 60_000,
        )
        signature = authority.sign(sim.DOMAIN_REQUEST_SIGNATURE, request.encode())
        leaf = sim.request_leaf(request, signature)
        ready = now()
        case.update(request=request, request_signature=signature, request_leaf=leaf, request_ready=ready)
        enqueue("request", index, ready)

    def declare(index):
        case = cases[index]
        m, r = case["metadata"], case["request"]
        store.erase(m.event_id)
        if store.contains(m.event_id):
            raise RuntimeError("The application row survived the deletion transaction")
        tombstone = sim.Tombstone(
            m.tenant_id, m.event_id, case["origin_leaf"], r.request_id,
            custodian.identity, m.resource_id, r.scope, signed_time(now()), r.version,
        )
        signature = custodian.sign(sim.DOMAIN_TOMBSTONE_SIGNATURE, tombstone.encode())
        case.update(tombstone=tombstone, tombstone_signature=signature, declared=now())

    def flush(stream, close):
        batch = pending.pop((stream, close))
        for offset in range(0, len(batch), BATCH_CAPACITY):
            indices = batch[offset:offset + BATCH_CAPACITY]
            leaves = [cases[index][f"{stream}_leaf"] for index in indices]
            batch_id = sim.reference_id(f"gate-batch-{next(ordinal)}")
            build_started = now()
            tree = sim.build_merkle_levels(leaves)
            append_started = now()
            anchor = ledger.append(batch_id, tree[-1][0], len(leaves), signed_time(append_started))
            certified = now()
            for position, index in enumerate(indices):
                case = cases[index]
                case.update({
                    f"{stream}_close": close,
                    f"{stream}_build": build_started,
                    f"{stream}_append": append_started,
                    f"{stream}_certified": certified,
                    f"{stream}_proof": sim.make_membership_proof(tree, position, batch_id),
                    f"{stream}_anchor": anchor,
                })
                if stream == "origin":
                    schedule(max(certified, case["intent"]), "authorize", index)
                else:
                    schedule(certified, "declare", index)

    for index, offset in enumerate(arrivals):
        schedule(start + int(offset), "origin", index)
    try:
        while events:
            tick, _, kind, item = heapq.heappop(events)
            delay = tick - now()
            if delay > 0:
                time.sleep(delay / 1e9)
            if kind == "origin":
                record_origin(item, tick)
            elif kind == "authorize":
                authorize(item)
            elif kind == "declare":
                declare(item)
            else:
                flush(*item)

        if pending or not ledger.verify_history():
            raise RuntimeError("Certification did not drain to a valid anchor history")
        rows = []
        for index, case in enumerate(cases):
            o, r = case["origin_certified"], case["request_certified"]
            if not (
                case["offered"] <= case["origin_ready"] < case["origin_close"]
                <= case["origin_build"] <= case["origin_append"] <= o
                <= case["request_ready"] < case["request_close"]
                <= case["request_build"] <= case["request_append"] <= r <= case["declared"]
                and case["intent"] <= case["request_ready"]
            ):
                raise RuntimeError("Observed timestamps violate the two certification gates")
            m, request, tombstone = case["metadata"], case["request"], case["tombstone"]
            package = sim.EvidencePackage(
                m, case["commitment"], case["origin_leaf"], case["origin_signature"],
                case["origin_proof"], case["origin_anchor"], request, case["request_signature"],
                case["request_proof"], case["request_anchor"], tombstone, case["tombstone_signature"],
            )
            target = sim.AuditTarget(
                m.tenant_id, m.event_id, m.resource_id, m.policy_id, request.request_id,
                custodian.identity, request.scope, case["origin_anchor"].record.batch_id,
                case["request_anchor"].record.batch_id, case["origin_leaf"], case["request_leaf"],
            )
            if not verifier.verify_case([package], [target])["complete"]:
                raise RuntimeError("A timed witness failed case verification")
            timings = {
                name + "_ns": case[name] - start for name in (
                    "offered", "origin_ready", "origin_close", "origin_build", "origin_append",
                    "origin_certified", "intent", "request_ready", "request_close", "request_build",
                    "request_append", "request_certified", "declared",
                )
            }
            rows.append({
                "replication": replication, "window_ms": window_ms, "case": index,
                "intent_delay_ms": int(intent_delays[index]),
                **timings,
                "origin_gate_ms": max(0, o - case["intent"]) / NS_PER_MS,
                "request_gate_ms": (r - case["request_ready"]) / NS_PER_MS,
                "request_batch_formation_ms": (case["request_close"] - case["request_ready"]) / NS_PER_MS,
                "request_append_ms": (r - case["request_append"]) / NS_PER_MS,
                "intent_to_declaration_ms": (case["declared"] - case["intent"]) / NS_PER_MS,
            })
        return rows
    finally:
        store.close()
        ledger.close()


def parse_arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--backend", choices=("local", "networked"), default="local")
    parser.add_argument("--keys", type=Path, help="key directory written by networked_quorum.py setup")
    parser.add_argument("--endpoints", default="", help="comma-separated host:port list, one per validator")
    parser.add_argument("--timeout", type=float, default=2.0)
    parser.add_argument("--tag", default="", help="suffix for output files; required for the networked backend")
    parser.add_argument("--note", default="", help="free text stored in the manifest, e.g. validator delay")
    arguments = parser.parse_args(argv)
    if arguments.backend == "networked" and (not arguments.keys or not arguments.endpoints or not arguments.tag):
        parser.error("--backend networked requires --keys, --endpoints and --tag")
    return arguments


def main(argv=None):
    arguments = parse_arguments(argv)
    BACKEND.update(
        kind=arguments.backend,
        keys=arguments.keys,
        endpoints=[item.strip() for item in arguments.endpoints.split(",") if item.strip()],
        timeout=arguments.timeout,
    )
    suffix = f"_{arguments.tag}" if arguments.tag else ""
    rows = []
    for replication in range(1, REPLICATIONS + 1):
        # Alternate which window runs first on the same matched arrival schedule.
        order = WINDOWS_MS if replication % 2 else WINDOWS_MS[::-1]
        for window in order:
            with tempfile.TemporaryDirectory(prefix="htgl-certification-") as temporary:
                rows.extend(measure_run(replication, window, Path(temporary)))
    frame = pd.DataFrame(rows).sort_values(["window_ms", "replication", "case"])
    summary = frame.groupby("window_ms").agg(
        cases=("case", "size"),
        blocked_origins=("origin_gate_ms", lambda v: int((v > 0).sum())),
        origin_gate_median_ms=("origin_gate_ms", "median"),
        origin_gate_p95_ms=("origin_gate_ms", lambda v: v.quantile(0.95)),
        request_gate_median_ms=("request_gate_ms", "median"),
        request_gate_p95_ms=("request_gate_ms", lambda v: v.quantile(0.95)),
        request_append_median_ms=("request_append_ms", "median"),
        intent_to_declaration_median_ms=("intent_to_declaration_ms", "median"),
        intent_to_declaration_p95_ms=("intent_to_declaration_ms", lambda v: v.quantile(0.95)),
    )
    RESULTS.mkdir(parents=True, exist_ok=True)
    frame.to_csv(RESULTS / f"certification_wait_cases{suffix}.csv", index=False)
    summary.to_csv(RESULTS / f"certification_wait_summary{suffix}.csv")
    manifest = {
        "evidence": "wall-clock local reference measurements with synthetic arrivals",
        "backend": (
            "in-process quorum" if arguments.backend == "local"
            else f"{len(BACKEND['endpoints'])} validator processes over TCP"
        ),
        "note": arguments.note,
        "arrival_seed": SEED,
        "replications_per_window": REPLICATIONS,
        "cases_per_replication": CASES,
        "offered_arrivals_per_second": ARRIVALS_PER_SECOND,
        "window_ms": WINDOWS_MS,
        "intent_delays_ms": INTENT_DELAYS_MS,
        "capacity": BATCH_CAPACITY,
        "host": {"os": platform.system(), "machine": platform.machine(), "python": platform.python_version(),
                 "sqlite": sqlite3.sqlite_version},
    }
    (RESULTS / f"certification_wait_manifest{suffix}.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(summary.to_string())


if __name__ == "__main__":
    main()
