"""Networked HTGL anchor quorum: validator processes and a networked ledger client.

Each validator runs as its own operating-system process with its own Ed25519 key
and its own durable prepare records, and answers prepare and commit requests over
TCP. The leader (the anchor signer) collects 2f+1 prepares and then 2f+1 commit
votes, exactly as the in-process ``simUp.QuorumAnchorLedger`` does, so the
certificates it produces verify with the unchanged ``TrustRegistry`` and
``EvidenceVerifier``.

Run every command from the repository root.

    # 1. Create keys and the public trust registry once.
    python networked_quorum.py setup --dir runs/networked/keys

    # 2. Start four validators, each in its own terminal (or on its own host).
    python networked_quorum.py validator --dir runs/networked/keys --index 0 --port 7400
    python networked_quorum.py validator --dir runs/networked/keys --index 1 --port 7401
    python networked_quorum.py validator --dir runs/networked/keys --index 2 --port 7402
    python networked_quorum.py validator --dir runs/networked/keys --index 3 --port 7403

    # 3. Measure certification latency from the leader.
    python networked_quorum.py bench --dir runs/networked/keys \
        --endpoints 127.0.0.1:7400,127.0.0.1:7401,127.0.0.1:7402,127.0.0.1:7403 \
        --anchors 500 --tag loopback

``--delay-ms`` and ``--jitter-ms`` on a validator add an emulated round-trip delay
to every request that validator answers. For hosts on different machines, start
validators with ``--host 0.0.0.0`` and copy the key directory to each host.
"""

from __future__ import annotations

import argparse
import json
import random
import secrets
import socket
import socketserver
import sqlite3
import statistics
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

import simUp as sim


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "paper_results"
LEDGER_LABEL = "net-ledger"
VALIDATOR_LABELS = tuple(f"net-validator-{i}" for i in range(4))
OTHER_LABELS = {
    "net-anchor": "anchor",
    "net-origin": "origin",
    "net-authority": "authority",
    "net-custodian": "custodian",
}
SESSION_BYTES = 16


# ---------------------------------------------------------------------------
# Keys
# ---------------------------------------------------------------------------


def setup_keys(directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    identities = [sim.SigningIdentity.generate(label, "validator") for label in VALIDATOR_LABELS]
    identities += [sim.SigningIdentity.generate(label, role) for label, role in OTHER_LABELS.items()]
    for identity, label in zip(identities, (*VALIDATOR_LABELS, *OTHER_LABELS)):
        record = {
            "label": label,
            "role": identity.role,
            "id": identity.identity.hex(),
            "private_key": identity.private_key.private_bytes_raw().hex(),
        }
        path = directory / f"{label}.key.json"
        path.write_text(json.dumps(record, indent=2) + "\n")
        path.chmod(0o600)
    trust = sim.TrustRegistry(identities, sim.reference_id(LEDGER_LABEL))
    (directory / "trust_registry.json").write_text(json.dumps(trust.public_manifest(), indent=2) + "\n")
    print(f"Wrote {len(identities)} keys and trust_registry.json to {directory}")


def load_identity(directory: Path, label: str) -> sim.SigningIdentity:
    record = json.loads((directory / f"{label}.key.json").read_text())
    key = Ed25519PrivateKey.from_private_bytes(bytes.fromhex(record["private_key"]))
    return sim.SigningIdentity(bytes.fromhex(record["id"]), record["role"], key)


def load_trust(directory: Path) -> sim.TrustRegistry:
    return sim.TrustRegistry.from_manifest(json.loads((directory / "trust_registry.json").read_text()))


# ---------------------------------------------------------------------------
# Validator process
# ---------------------------------------------------------------------------


class ValidatorState:
    """One validator's key, durable prepare records and emulated delay."""

    def __init__(
        self,
        identity: sim.SigningIdentity,
        trust: sim.TrustRegistry,
        database: Path,
        delay_ms: float,
        jitter_ms: float,
        seed: int,
    ):
        if identity.identity not in trust.validators:
            raise ValueError("this key is not a registered validator")
        self.identity, self.trust = identity, trust
        self.delay_ms, self.jitter_ms = float(delay_ms), float(jitter_ms)
        self.random = random.Random(seed)
        self.random_lock = threading.Lock()
        self.db_lock = threading.Lock()
        self.db = sqlite3.connect(
            str(database), isolation_level=None, check_same_thread=False, timeout=30
        )
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=FULL")
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS prepared(session BLOB NOT NULL, height INTEGER NOT NULL, "
            "digest BLOB NOT NULL, PRIMARY KEY(session, height)) WITHOUT ROWID"
        )

    def pause(self) -> None:
        if self.delay_ms <= 0 and self.jitter_ms <= 0:
            return
        with self.random_lock:
            value = self.random.uniform(max(0.0, self.delay_ms - self.jitter_ms), self.delay_ms + self.jitter_ms)
        time.sleep(value / 1000)

    def _proposal(self, message: dict) -> tuple[bytes, sim.AnchorRecord, bytes, bytes, bytes] | None:
        session = bytes.fromhex(message["session"])
        if len(session) != SESSION_BYTES:
            return None
        record = sim.AnchorRecord.decode(bytes.fromhex(message["record"]))
        signature = bytes.fromhex(message["signature"])
        unsigned = sim.FinalizedAnchor(record, signature, ())
        if not unsigned.authenticity(self.trust):
            return None
        vote_message = record.height.to_bytes(8, "big") + unsigned.digest
        return session, record, signature, unsigned.digest, vote_message

    def prepare(self, message: dict) -> dict:
        proposal = self._proposal(message)
        if proposal is None:
            return {"ok": False, "error": "UNAUTHENTICATED_PROPOSAL"}
        session, record, _signature, digest, vote_message = proposal
        with self.db_lock:
            self.db.execute("BEGIN IMMEDIATE")
            try:
                row = self.db.execute(
                    "SELECT digest FROM prepared WHERE session=? AND height=?", (session, record.height)
                ).fetchone()
                if row and bytes(row[0]) != digest:
                    self.db.execute("COMMIT")
                    return {"ok": False, "error": "PREPARED_OTHER_DIGEST"}
                if not row:
                    self.db.execute(
                        "INSERT INTO prepared VALUES(?,?,?)", (session, record.height, digest)
                    )
                self.db.execute("COMMIT")
            except BaseException:
                if self.db.in_transaction:
                    self.db.execute("ROLLBACK")
                raise
        return {
            "ok": True,
            "validator": self.identity.identity.hex(),
            "vote": self.identity.sign(sim.DOMAIN_PREPARE, vote_message).hex(),
        }

    def commit(self, message: dict) -> dict:
        proposal = self._proposal(message)
        if proposal is None:
            return {"ok": False, "error": "UNAUTHENTICATED_PROPOSAL"}
        session, record, _signature, digest, vote_message = proposal
        seen: set[bytes] = set()
        for validator_hex, signature_hex in message.get("prepares", []):
            validator, signature = bytes.fromhex(validator_hex), bytes.fromhex(signature_hex)
            if validator in seen or validator not in self.trust.validators:
                continue
            if self.trust.verifies(validator, "validator", sim.DOMAIN_PREPARE, vote_message, signature):
                seen.add(validator)
        if len(seen) < self.trust.quorum:
            return {"ok": False, "error": "INSUFFICIENT_PREPARE_CERTIFICATE"}
        with self.db_lock:
            row = self.db.execute(
                "SELECT digest FROM prepared WHERE session=? AND height=?", (session, record.height)
            ).fetchone()
        if not row or bytes(row[0]) != digest:
            return {"ok": False, "error": "NOT_PREPARED_FOR_DIGEST"}
        return {
            "ok": True,
            "validator": self.identity.identity.hex(),
            "vote": self.identity.sign(sim.DOMAIN_COMMIT, vote_message).hex(),
        }

    def handle(self, message: dict) -> dict:
        operation = message.get("op")
        if operation == "ping":
            return {"ok": True, "validator": self.identity.identity.hex()}
        if operation == "prepare":
            return self.prepare(message)
        if operation == "commit":
            return self.commit(message)
        return {"ok": False, "error": "UNKNOWN_OPERATION"}


class ValidatorHandler(socketserver.StreamRequestHandler):
    def setup(self) -> None:
        super().setup()
        self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

    def handle(self) -> None:
        state: ValidatorState = self.server.state  # type: ignore[attr-defined]
        for line in self.rfile:
            try:
                message = json.loads(line)
                state.pause()
                reply = state.handle(message)
            except (ValueError, KeyError, TypeError, sim.EvidenceFormatError) as error:
                reply = {"ok": False, "error": type(error).__name__}
            self.wfile.write((json.dumps(reply) + "\n").encode())
            self.wfile.flush()


class ValidatorServer(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True


def run_validator(arguments: argparse.Namespace) -> None:
    label = VALIDATOR_LABELS[arguments.index]
    identity = load_identity(arguments.dir, label)
    trust = load_trust(arguments.dir)
    database = arguments.dir / f"{label}.prepared.sqlite"
    state = ValidatorState(
        identity, trust, database, arguments.delay_ms, arguments.jitter_ms, seed=arguments.index
    )
    server = ValidatorServer((arguments.host, arguments.port), ValidatorHandler)
    server.state = state  # type: ignore[attr-defined]
    print(
        f"{label} listening on {arguments.host}:{arguments.port} "
        f"(delay {arguments.delay_ms} ms, jitter {arguments.jitter_ms} ms); Ctrl-C to stop",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


# ---------------------------------------------------------------------------
# Networked ledger client (the leader)
# ---------------------------------------------------------------------------


class ValidatorLink:
    """One persistent TCP connection to a validator; failures count as no reply."""

    def __init__(self, endpoint: str, timeout: float):
        host, port = endpoint.rsplit(":", 1)
        self.address, self.timeout = (host, int(port)), timeout
        self.sock: socket.socket | None = None
        self.stream = None
        self.lock = threading.Lock()

    def close(self) -> None:
        for item in (self.stream, self.sock):
            try:
                if item is not None:
                    item.close()
            except OSError:
                pass
        self.sock = self.stream = None

    def call(self, message: dict) -> dict | None:
        with self.lock:
            try:
                if self.sock is None:
                    self.sock = socket.create_connection(self.address, timeout=self.timeout)
                    self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                    self.stream = self.sock.makefile("rwb")
                self.stream.write((json.dumps(message) + "\n").encode())
                self.stream.flush()
                line = self.stream.readline()
                if not line:
                    raise ConnectionError("validator closed the connection")
                return json.loads(line)
            except (OSError, ValueError):
                self.close()
                return None


class NetworkedQuorumLedger:
    """Drop-in replacement for ``simUp.QuorumAnchorLedger`` over TCP validators."""

    def __init__(
        self,
        path: Path,
        signer: sim.SigningIdentity,
        trust: sim.TrustRegistry,
        endpoints: list[str],
        timeout: float = 2.0,
    ):
        if len(endpoints) != len(trust.validators):
            raise ValueError("one endpoint per registered validator is required")
        self.path, self.signer, self.trust = path, signer, trust
        self.links = [ValidatorLink(endpoint, timeout) for endpoint in endpoints]
        self.session = secrets.token_bytes(SESSION_BYTES)
        self.pool = ThreadPoolExecutor(max_workers=len(self.links))
        self.rounds: list[dict[str, float]] = []
        self.connection = sim.database_connection(path)
        self.connection.executescript("""
            CREATE TABLE IF NOT EXISTS anchors(height INTEGER PRIMARY KEY, batch_id BLOB UNIQUE NOT NULL, digest BLOB UNIQUE NOT NULL, certificate BLOB NOT NULL);
            CREATE TRIGGER IF NOT EXISTS anchors_no_update BEFORE UPDATE ON anchors BEGIN SELECT RAISE(ABORT,'append-only anchor log'); END;
            CREATE TRIGGER IF NOT EXISTS anchors_no_delete BEFORE DELETE ON anchors BEGIN SELECT RAISE(ABORT,'append-only anchor log'); END;
        """)

    def close(self) -> None:
        self.pool.shutdown(wait=True)
        for link in self.links:
            link.close()
        self.connection.close()

    def head(self) -> tuple[int, bytes]:
        row = self.connection.execute(
            "SELECT height,digest FROM anchors ORDER BY height DESC LIMIT 1"
        ).fetchone()
        return (int(row[0]), bytes(row[1])) if row else (0, sim.ZERO_HASH)

    def _collect(self, message: dict, domain: bytes, vote_message: bytes) -> list[tuple[bytes, bytes]]:
        replies = list(self.pool.map(lambda link: link.call(message), self.links))
        votes: list[tuple[bytes, bytes]] = []
        seen: set[bytes] = set()
        for reply in replies:
            if not reply or not reply.get("ok"):
                continue
            validator, signature = bytes.fromhex(reply["validator"]), bytes.fromhex(reply["vote"])
            if validator in seen or validator not in self.trust.validators:
                continue
            if self.trust.verifies(validator, "validator", domain, vote_message, signature):
                seen.add(validator)
                votes.append((validator, signature))
        return votes

    def append(self, batch_id: bytes, root: bytes, count: int, timestamp_ms: int) -> sim.FinalizedAnchor:
        if self.connection.execute("SELECT 1 FROM anchors WHERE batch_id=?", (batch_id,)).fetchone():
            raise sim.EvidenceFormatError("batch identity already anchored")
        height, previous = self.head()
        if height:
            prior = self.connection.execute(
                "SELECT certificate FROM anchors WHERE height=?", (height,)
            ).fetchone()
            if timestamp_ms < sim.FinalizedAnchor.decode(bytes(prior[0])).record.created_at_ms:
                raise sim.EvidenceFormatError("anchor timestamp regresses")
        record = sim.AnchorRecord(
            self.trust.ledger_id, batch_id, root, count, timestamp_ms, height + 1, previous, self.signer.identity
        )
        signature = self.signer.sign(sim.DOMAIN_ANCHOR_SIGNATURE, record.encode())
        unsigned = sim.FinalizedAnchor(record, signature, ())
        vote_message = record.height.to_bytes(8, "big") + unsigned.digest
        base = {"session": self.session.hex(), "record": record.encode().hex(), "signature": signature.hex()}
        started = time.perf_counter_ns()
        prepares = self._collect({"op": "prepare", **base}, sim.DOMAIN_PREPARE, vote_message)
        prepared = time.perf_counter_ns()
        if len(prepares) < self.trust.quorum:
            raise sim.EvidenceFormatError(
                f"insufficient prepare quorum over the network ({len(prepares)}/{self.trust.quorum})"
            )
        commit = {"op": "commit", **base, "prepares": [[i.hex(), s.hex()] for i, s in prepares]}
        votes = self._collect(commit, sim.DOMAIN_COMMIT, vote_message)
        committed = time.perf_counter_ns()
        if len(votes) < self.trust.quorum:
            raise sim.EvidenceFormatError(
                f"insufficient commit quorum over the network ({len(votes)}/{self.trust.quorum})"
            )
        certificate = sim.FinalizedAnchor(record, signature, tuple(sorted(votes))[: self.trust.quorum])
        if not certificate.authenticity(self.trust) or not certificate.finality(self.trust):
            raise sim.EvidenceFormatError("networked certificate failed verification")
        self.connection.execute("BEGIN IMMEDIATE")
        try:
            self.connection.execute(
                "INSERT INTO anchors VALUES(?,?,?,?)",
                (record.height, batch_id, certificate.digest, certificate.encode()),
            )
            self.connection.execute("COMMIT")
        except BaseException:
            if self.connection.in_transaction:
                self.connection.execute("ROLLBACK")
            raise
        stored = time.perf_counter_ns()
        self.rounds.append(
            {
                "prepare_ms": (prepared - started) / 1e6,
                "commit_ms": (committed - prepared) / 1e6,
                "store_ms": (stored - committed) / 1e6,
                "total_ms": (stored - started) / 1e6,
                "prepares": len(prepares),
                "commit_votes": len(votes),
            }
        )
        return certificate

    def lookup(self, batch_id: bytes) -> sim.FinalizedAnchor:
        row = self.connection.execute(
            "SELECT certificate FROM anchors WHERE batch_id=?", (batch_id,)
        ).fetchone()
        if not row:
            raise sim.EvidenceFormatError("anchor not found")
        value = sim.FinalizedAnchor.decode(bytes(row[0]))
        if not value.authenticity(self.trust) or not value.finality(self.trust):
            raise sim.EvidenceFormatError("stored anchor certificate failed verification")
        return value

    def verify_history(self) -> bool:
        previous, height, timestamp = sim.ZERO_HASH, 0, 0
        for row in self.connection.execute("SELECT height,digest,certificate FROM anchors ORDER BY height"):
            anchor = sim.FinalizedAnchor.decode(bytes(row[2]))
            if (
                row[0] != height + 1
                or anchor.record.height != row[0]
                or anchor.record.previous_digest != previous
                or anchor.record.created_at_ms < timestamp
                or anchor.digest != bytes(row[1])
                or not anchor.authenticity(self.trust)
                or not anchor.finality(self.trust)
            ):
                return False
            previous, height, timestamp = anchor.digest, anchor.record.height, anchor.record.created_at_ms
        return True


# ---------------------------------------------------------------------------
# Certification latency benchmark
# ---------------------------------------------------------------------------


def run_bench(arguments: argparse.Namespace) -> None:
    import tempfile

    import pandas as pd

    trust = load_trust(arguments.dir)
    signer = load_identity(arguments.dir, "net-anchor")
    endpoints = [item.strip() for item in arguments.endpoints.split(",") if item.strip()]
    rng = np.random.default_rng(arguments.seed)
    rows, failures, consecutive = [], 0, 0
    with tempfile.TemporaryDirectory(prefix="htgl-networked-") as temporary:
        ledger = NetworkedQuorumLedger(
            Path(temporary) / "leader.sqlite", signer, trust, endpoints, timeout=arguments.timeout
        )
        try:
            clock = time.time_ns() // 1_000_000
            for index in range(arguments.anchors):
                root = rng.bytes(32)
                try:
                    ledger.append(sim.reference_id(f"bench-{arguments.tag}-{index}"), root, 32, clock + index)
                    rows.append({"anchor": index, "certified": True, **ledger.rounds[-1]})
                    consecutive = 0
                except sim.EvidenceFormatError as error:
                    failures += 1
                    consecutive += 1
                    rows.append({"anchor": index, "certified": False, "error": str(error)})
                    if consecutive >= arguments.max_consecutive_failures:
                        break
            history = ledger.verify_history()
        finally:
            ledger.close()
    frame = pd.DataFrame(rows)
    RESULTS.mkdir(parents=True, exist_ok=True)
    frame.to_csv(RESULTS / f"networked_bench_{arguments.tag}.csv", index=False)
    certified = frame[frame.certified] if "certified" in frame else frame.iloc[0:0]
    summary = {
        "tag": arguments.tag,
        "endpoints": len(endpoints),
        "anchors_attempted": int(len(frame)),
        "anchors_certified": int(len(certified)),
        "failures": int(failures),
        "history_verified": bool(history),
        "server_delay_note": arguments.note,
    }
    for column in ("prepare_ms", "commit_ms", "store_ms", "total_ms"):
        if len(certified):
            values = certified[column].to_numpy(dtype=float)
            summary[f"{column}_median"] = float(np.median(values))
            summary[f"{column}_p95"] = float(np.quantile(values, 0.95))
            summary[f"{column}_p99"] = float(np.quantile(values, 0.99))
    if len(certified):
        summary["certified_anchors_per_second_sequential"] = float(1000 / statistics.mean(certified.total_ms))
    (RESULTS / f"networked_bench_{arguments.tag}.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------


def parse(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)

    setup = commands.add_parser("setup", help="create keys and the public trust registry")
    setup.add_argument("--dir", type=Path, required=True)

    validator = commands.add_parser("validator", help="run one validator process")
    validator.add_argument("--dir", type=Path, required=True)
    validator.add_argument("--index", type=int, choices=range(4), required=True)
    validator.add_argument("--host", default="127.0.0.1")
    validator.add_argument("--port", type=int, required=True)
    validator.add_argument("--delay-ms", type=float, default=0.0, help="emulated round-trip delay per request")
    validator.add_argument("--jitter-ms", type=float, default=0.0)

    bench = commands.add_parser("bench", help="measure certification latency from the leader")
    bench.add_argument("--dir", type=Path, required=True)
    bench.add_argument("--endpoints", required=True, help="comma-separated host:port list, one per validator")
    bench.add_argument("--anchors", type=int, default=500)
    bench.add_argument("--tag", required=True)
    bench.add_argument("--timeout", type=float, default=2.0)
    bench.add_argument("--seed", type=int, default=20261127)
    bench.add_argument("--max-consecutive-failures", type=int, default=3)
    bench.add_argument("--note", default="", help="free text recorded in the summary, e.g. the validator delay")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    arguments = parse(argv)
    if arguments.command == "setup":
        setup_keys(arguments.dir)
    elif arguments.command == "validator":
        run_validator(arguments)
    else:
        run_bench(arguments)


if __name__ == "__main__":
    main()
