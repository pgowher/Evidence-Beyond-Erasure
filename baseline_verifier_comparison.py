"""Compare HTGL inspection with the checks that prior evidence systems perform.

Three verifiers see the same signed fixtures and the same attacks:

* inclusion-only: certified anchor plus Merkle inclusion of both leaves, which is
  what an authenticated log such as Certificate Transparency establishes;
* signed-consistency: every HTGL check except the independent audit target, so
  the case is read from the witness itself. This is what quorum-certified
  deletion records establish when evidence is checked against the ledger state
  that produced it, and it is the ablation reported in formal_model_verification;
* HTGL: full inspection against the auditor's independent target.

Run from the repository root:
    python baseline_verifier_comparison.py            # 4,096 fixtures
    python baseline_verifier_comparison.py --count 256  # quick check
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import tempfile
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

import simUp as sim


RESULTS = Path(__file__).resolve().parent / "paper_results"
VERIFIERS = ("inclusion_only", "signed_consistency", "htgl")


def inclusion_only(package: sim.EvidencePackage, trust: sim.TrustRegistry) -> bool:
    try:
        package.origin_proof.encode()
        package.request_proof.encode()
        request_leaf = sim.request_leaf(package.request, package.request_signature)
        for proof, anchor, leaf in (
            (package.origin_proof, package.origin_anchor, package.leaf),
            (package.request_proof, package.request_anchor, request_leaf),
        ):
            if not anchor.authenticity(trust) or not anchor.finality(trust):
                return False
            if (proof.batch_id, proof.leaf_count) != (anchor.record.batch_id, anchor.record.leaf_count):
                return False
            if not proof.verify(leaf, anchor.record.root):
                return False
        return True
    except (sim.EvidenceFormatError, ValueError, TypeError, AttributeError):
        return False


def attacks(fixture: dict) -> list[tuple[str, str, int, sim.EvidencePackage]]:
    """Yield (category, kind, index, witness) for every fixture."""
    packages = fixture["packages"]
    custodian = fixture["custodians"][0]
    count = len(packages)

    def resign(p: sim.EvidencePackage, t: sim.Tombstone) -> sim.EvidencePackage:
        return dataclasses.replace(
            p, tombstone=t, tombstone_signature=custodian.sign(sim.DOMAIN_TOMBSTONE_SIGNATURE, t.encode())
        )

    rows = []
    for index, p in enumerate(packages):
        nxt = packages[(index + 1) % count]
        honest_kind = "boundary" if fixture["truth"][index]["application_payload_present"] else "honest"
        rows.append(("honest_witness" if honest_kind == "honest" else "declaration_over_retained_row",
                     honest_kind, index, p))
        rows.append(("whole_witness_substitution", "attack", index, nxt))
        rows.append((
            "cross_case_declaration",
            "attack",
            index,
            dataclasses.replace(p, tombstone=nxt.tombstone, tombstone_signature=nxt.tombstone_signature),
        ))
        rows.append((
            "declaration_outside_scope",
            "attack",
            index,
            resign(p, dataclasses.replace(p.tombstone, scope=p.tombstone.scope ^ 1)),
        ))
        rows.append((
            "declaration_before_request",
            "attack",
            index,
            resign(p, dataclasses.replace(p.tombstone, erased_at_ms=p.request.requested_at_ms - 1)),
        ))
        rows.append((
            "declaration_after_expiry",
            "attack",
            index,
            resign(p, dataclasses.replace(p.tombstone, erased_at_ms=p.request.expires_at_ms + 1)),
        ))
        if p.origin_proof.siblings:
            proof = p.origin_proof
            mutated = dataclasses.replace(
                proof, siblings=(sim.flip_first_byte(proof.siblings[0]), *proof.siblings[1:])
            )
            rows.append(("modified_merkle_path", "attack", index, dataclasses.replace(p, origin_proof=mutated)))
        rows.append((
            "insufficient_quorum",
            "attack",
            index,
            dataclasses.replace(
                p,
                origin_anchor=dataclasses.replace(
                    p.origin_anchor, votes=p.origin_anchor.votes[: fixture["trust"].quorum - 1]
                ),
            ),
        ))
    return rows


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--count", type=int, default=4096)
    arguments = parser.parse_args(argv)
    if arguments.count < 2:
        parser.error("at least two fixtures are required for substitution")

    with tempfile.TemporaryDirectory(prefix="htgl-baselines-") as temporary:
        fixture = sim.make_protocol_fixture(arguments.count, Path(temporary))
        trust = fixture["trust"]
        verifier = sim.EvidenceVerifier(trust)
        targets = fixture["targets"]
        counts: dict[tuple[str, str, str], list[int]] = defaultdict(lambda: [0, 0])
        latency: dict[tuple[str, str], list[float]] = defaultdict(list)
        for category, kind, index, witness in attacks(fixture):
            decisions = {}
            start = time.perf_counter_ns()
            decisions["inclusion_only"] = inclusion_only(witness, trust)
            middle = time.perf_counter_ns()
            decisions["signed_consistency"] = verifier.verify(witness, sim.self_consistent_target(witness))[0]
            later = time.perf_counter_ns()
            decisions["htgl"] = verifier.verify(witness, targets[index])[0]
            end = time.perf_counter_ns()
            for name, elapsed in zip(VERIFIERS, (middle - start, later - middle, end - later)):
                latency[(category, name)].append(elapsed / 1000)
            for name in VERIFIERS:
                bucket = counts[(category, kind, name)]
                bucket[0] += 1
                bucket[1] += int(decisions[name])
        fixture["ledger"].close()
        fixture["store"].close()

    rows = []
    for (category, kind, name), (trials, accepted) in counts.items():
        rows.append({
            "category": category,
            "kind": kind,
            "verifier": name,
            "trials": trials,
            "accepted": accepted,
            "accepted_fraction": accepted / trials,
            "median_us": float(np.median(latency[(category, name)])),
        })
    frame = pd.DataFrame(rows)
    order = list(dict.fromkeys(frame.category))
    frame["category"] = pd.Categorical(frame.category, order, ordered=True)
    frame = frame.sort_values(["category", "verifier"])
    RESULTS.mkdir(parents=True, exist_ok=True)
    frame.to_csv(RESULTS / "baseline_verifier_comparison.csv", index=False)
    wide = frame.pivot_table(index=["category", "kind"], columns="verifier", values="accepted",
                             observed=True, aggfunc="sum")
    trials = frame.pivot_table(index=["category", "kind"], columns="verifier", values="trials",
                               observed=True, aggfunc="sum")
    print("Accepted / trials per verifier")
    print((wide.astype(int).astype(str) + "/" + trials.astype(int).astype(str))[list(VERIFIERS)].to_string())
    manifest = {
        "fixtures": arguments.count,
        "verifiers": {
            "inclusion_only": "certified anchor and Merkle inclusion of origin and request leaves",
            "signed_consistency": "all HTGL checks with the target derived from the witness",
            "htgl": "all HTGL checks against the independent audit target",
        },
        "interpretation": "acceptance of an attack row is a false acceptance; acceptance of the retained-row "
                          "row is expected for every verifier because the signed evidence is identical",
    }
    (RESULTS / "baseline_verifier_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
