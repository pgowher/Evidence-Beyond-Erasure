# Target binding of HTGL inspection: statement and proof

This note gives the full proof of Theorem 1 in Section III of the paper. The code it refers to is `simUp.py`: `EvidenceVerifier.verify`, the canonical codecs (`EvidenceMetadata`, `ErasureRequest`, `Tombstone`, `AnchorRecord`, `FinalizedAnchor`), `structured_leaf`, `request_leaf`, `MembershipProof.verify` and `TrustRegistry.verifies`.

## 1. Setting

`H` is SHA-256. `Enc(·)` is the canonical framed encoding of a record. The domain separators `d_L`, `d_R`, `d_T` and `d_M` are distinct, fixed byte strings that end in `0x00`. Signatures are Ed25519 under the registered keys in the trust registry `K`.

**Honest case.** For a case `(i, r, u)`, the honest execution produced:
- origin metadata `M*` and commitment `c*`, with `ℓ* = H(d_L ‖ Enc(M*) ‖ c*)`;
- an authority-signed request `R*` with signature `σ*`, with `ℓ*_r = H(d_R ‖ Enc(R*) ‖ σ*)`;
- the set `S_u` of declarations that custodian `u` actually signed.

**Authentic inputs.** The audit target `X` is authentic: its pinned origin leaf equals `ℓ*`, its pinned request leaf equals `ℓ*_r`, and its identifiers, scope and batch IDs are those of the honest case. The registry `K` is authentic: it maps each identity to its true role and public key, and it names `3f+1` validators with quorum `q = 2f+1`.

**Adversary.** `A` runs in probabilistic polynomial time. It sees every public value and every honestly produced witness for every case. It may obtain signatures from honest parties on records they would sign in the protocol (a signing oracle), and it may hold the keys of up to `f` validators. It does not hold the key of custodian `u`, of the authority, of the originator or of the anchor signer. It outputs a witness `W`. Write `M_W`, `c_W`, `R_W`, `σ_W` and `T_W` for the corresponding fields of `W`.

**Winning.** `A` wins if `Inspect(W, X, K)` accepts and at least one of the following holds:
- (a) `(M_W, c_W) ≠ (M*, c*)`;
- (b) `(R_W, σ_W) ≠ (R*, σ*)`;
- (c) `T_W ∉ S_u`;
- (d) the declaration's tenant, event, origin leaf, request ID or resource differs from the honest case, or its scope or version differs from `R*`, or its custodian is not `u`.

## 2. Lemma (injective preimages)

Let `x ↦ d ‖ Enc(x) ‖ y` be formed with a fixed prefix `d`, a canonical encoding `Enc` and a suffix `y` of fixed length. Then distinct pairs `(x, y) ≠ (x', y')` give distinct byte strings.

*Proof.* `Enc(x)` begins with the 11-byte header `HTGL ‖ BE16(2) ‖ BE8(k) ‖ BE32(|body|)`, so the length of `Enc(x)` is determined by its own prefix. The string therefore splits uniquely into `d`, `Enc(x)` and `y`, because `|y|` is fixed: 32 bytes for a commitment and 64 for a signature.

The decoder accepts only canonical input. It re-encodes what it decoded and compares the bytes (`decode(...).encode() == data`), so `Enc` is injective on decodable records. Distinct pairs therefore give distinct strings. ∎

## 3. Theorem 1 (target binding)

For every adversary `A` as above:

`Pr[A wins] ≤ Adv^cr_H(B_1) + Adv^euf-cma_Ed25519(B_2)`

Here `B_1` is a collision finder for SHA-256 and `B_2` is a forger against custodian `u`'s key. Both run in time close to that of `A`.

*Proof.* Suppose `Inspect(W, X, K)` accepts. We bound each winning condition in turn.

**(a)** Acceptance implies *ReconstructOrigin*, `H(d_L ‖ Enc(M_W) ‖ c_W) = ℓ_W`, and *TargetMatch*, `ℓ_W = ℓ*`. If `(M_W, c_W) ≠ (M*, c*)`, the Lemma gives two distinct strings with the same SHA-256 digest. `B_1` runs `A`, computes both strings and outputs them as a collision.

**(b)** Acceptance implies *TargetMatch* on the request leaf: `H(d_R ‖ Enc(R_W) ‖ σ_W) = ℓ*_r`. A second application of the Lemma, with `|σ| = 64`, turns `(R_W, σ_W) ≠ (R*, σ*)` into a SHA-256 collision, which `B_1` outputs.

**(c)** Acceptance implies *RoleSignatures*. The registry's custodian key for the custodian named in `T_W` verifies the signature over `d_T ‖ Enc(T_W)`. *TargetMatch* fixes that custodian to `u`, the one `X` names. If `T_W ∉ S_u`, this is a valid signature on a message `u` never signed. `B_2` receives `u`'s public key and answers `A`'s signing queries for `u` with its own oracle. It simulates every other party itself, since it generates their keys, and outputs `(Enc(T_W), σ_T)` as a forgery. The identities and messages of the other parties are domain-separated, so no other signature verifies under `u`'s key for `d_T`.

**(d)** Given that (a) and (b) fail, acceptance also implies:
- *Linkage*: `T_W.tenant`, `T_W.event`, `T_W.origin_leaf`, `T_W.request_id` and `T_W.resource` equal those of `M*` and `R*`;
- *ScopeRosterVersion*: `T_W.custodian ∈ C_{R*}`, `T_W.scope = R*.scope` and `T_W.version = R*.version`;
- *TargetMatch*: `T_W.custodian = X.custodian = u`.

So (d) cannot hold together with acceptance unless (a) or (b) holds.

The events are bounded by the two reductions, and a union bound gives the theorem. ∎

## 4. Corollary (whole-witness substitution)

Let `W'` be any witness, honest or not, for a case `X'` whose pinned origin leaf or request leaf differs from that of `X`. If `Inspect(W', X, K)` accepts, then `W'` wins condition (a) or (b) against `X`. So the probability is at most `Adv^cr_H`. The experiment `coherent_whole_witness_substitution` (0/4,096 accepted) and the ablation `substitution_without_independent_target` (4,096/4,096 accepted) instantiate this corollary with and without the independent target.

## 5. Lemma (certificate soundness)

This lemma is not needed for Theorem 1. It gives what *BothCertificates* and *BothMembers* add. Assume the anchor signer is honest, at most `f` validators are faulty, and Ed25519 is unforgeable. If inspection accepts, each pinned leaf lies under a root that the anchor signer proposed at the stated height and that at least `f+1` honest validators committed.

Moreover, no two accepted certificates exist for the same ledger height with different digests.

*Proof.* A certificate carries `q = 2f+1` distinct registered validator votes on `d_commit ‖ BE64(h) ‖ H(Enc(A^rec) ‖ σ_A)`. At most `f` of them are faulty, so at least `f+1` are honest.

An honest validator signs a commit only for a digest that it durably prepared at that height. In the networked implementation that is per session and height. It prepares only proposals that carry a valid anchor-signer signature. Forging either signature breaks EUF-CMA. The root therefore comes from an anchor-signer proposal.

Two certificates at one height have vote sets of size `2f+1` among `3f+1` validators. They intersect in at least `f+1` validators, at least one of them honest. That validator would have prepared two different digests at one height, which its durable record forbids. Membership uses `MembershipProof.verify` with the signed leaf count. A path to the certified root for a leaf other than the one built into the tree yields a SHA-256 collision, since parents are domain-separated by `d_M` and leaves are recomputed from records. ∎

## 6. What the theorem does not cover

The theorem says nothing about:
- whether the custodian erased data (a declaration over a retained row is in `S_u`);
- the declaration's timestamp beyond *SignedOrder*, because the declaration is not anchored;
- custodians missing from the roster;
- liveness of the anchor service.

Section III of the paper lists these limits under its threat model.
