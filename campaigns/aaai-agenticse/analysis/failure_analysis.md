# aaai-agenticse: effort, contrasting tasks and failures

Hand-written from the committed analysis (`results.csv`, `trajectories.csv`,
`agent_attempts.csv`, `component_failures.csv`), the figures and tables made by
`scripts/plot_campaign.py`, and a reading of the agents' saved patches and transcripts. One trial
per task and model, so every count describes these 29 tasks. None of it is an estimate of a rate.

Figures: `figures/effort` (per-task effort, both models), `figures/failures` (every unresolved task
and model), `figures/build_test_attempts` (the agents' own builds and test runs). Table:
`tables/failures` (one row per unresolved task and model).

## 1. Effort per task

`figures/effort` puts each task's two runs on one line, grouped by who resolved it.

- **GLM-5.3-Flash made more tool calls than GPT-6.2-Sol on all 29 tasks**, a median of 5.3 times as
  many. It's the cheaper model per token, so it still cost less on 13 of the 29.
- **The gap is widest where both fail.** On the 12 tasks neither resolved, GLM made a median of 131
  calls and spent $5.25 in total; GPT made 17 and spent $2.71. GLM keeps going (builds, tests,
  edits) on tasks it doesn't solve. Extra effort there adds cost but no resolved task.
- **More calls is not what decides the outcome.** On the 9 tasks both resolved, GLM still used a
  median of 52 calls to GPT's 16. Effort tracks the model, not the task's outcome. The useful
  comparison is the 8 tasks where the models disagree.

## 2. The 8 contrasting tasks: cause and effect

| Task | Resolved by | Loser's effort | Cause in the losing run | Effect (graded) |
|---|---|---|---|---|
| rpgp-57c0 (SLH-DSA, Rust) | GLM | GPT: 4 calls, never built | Implemented only the three `PublicKeyAlgorithm` identifiers the 13-line contract names, and said so: "covers the public identifier contract, not signing or verification". | Held-out tests don't compile: tests not run, 0/24 |
| keycloak-df76 (ML-DSA, Java) | GLM | GPT: 7 calls, no tests run | Made `AKPUtils.PREFIXES` a `private Map<String, String>` of hex. The held-out test reads it from the same package as `Map<String, byte[]>`. The contract only checks that a field `PREFIXES` of some `Map` type exists. | Test sources don't compile: build failed, 0/80 |
| activeledger-3c3d (ML-DSA + Falcon, TS) | GLM | GPT: 16 calls, no tests run | No defect found. Rescored on its own three times through `score_patch`, the same patch passed 16/16 every time (see section 4). The failing test makes 2 keygens and 80 pure-JS signatures in one mocha test under mocha's 2 s default timeout. | 1/16 failed in the campaign run |
| ssh.net-cb19 (ML-KEM hybrid KEX, C#) | GPT | GLM: 61 calls | Hashed the ML-KEM shared secret with SHA3-256 before combining it (X-Wing's combiner). `mlkem768x25519-sha256` is SHA-256(K_PQ ‖ K_CL). Its own checks were the 21 existing key-exchange unit tests, which never talk to a real server. | Integration test against OpenSSH fails, 0/1 |
| ngchain-8cf7 (ML-DSA + SLH-DSA, TS) | GPT | GLM: 45 calls | Changed only `crypto.ts`. `serialize()` still writes scheme ‖ secp256k1 private key, and `deserialize()` still rejects any other scheme. GPT moved wallets to scheme ‖ seed (what the existing error message already describes) and updated the signer, tx and commitment code. | 4 wallet round-trip tests fail, 27/31 |
| orion-4d07 (ML-KEM, Rust) | GPT | GLM: 26 calls | `EncapsulationKey::from_slice` checks only the length, not FIPS 203's modulus check (§7.2). Keygen and encap/decap also disagree with NIST's ACVP vectors. Its own tests were round trips, which pass as long as both sides share the bug (last run 3/3). | 3 C2SP bad-key tests and 2 ACVP tests fail, 14/19 |
| openssl-15e2 (ML-KEM, C) | GPT | GLM: 111 calls | Its internal ML-KEM API compiles against the held-out `mlkem_internal_test` but fails one of its checks; the EVP-level test passes. GLM wrote its own `mlkem_internal_test.c` against its own reading of that API. It passed in GLM's sandbox; the scorer discards test files. Which check fails is not pinned down. | 1/2 failed |
| age-c6fc (ML-KEM hybrid, Go) | GPT | GLM: 92 calls | Library tests all pass (243). The CLI end-to-end script `cmd/age/testdata/hybrid.txt` fails: it decrypts with a fixed upstream key file and checks error messages, and plugin conversion. Both models wrap the recipient the same way (HPKE suite, `postquantum` label). Not pinned down. | `TestScript/hybrid` fails, 243/245 |

### What the contrast says

- **GPT loses by stopping early.** On all three tasks GLM alone resolved, GPT made 4–16 calls and
  ran no tests. On rpgp-57c0 it built nothing and stated that it was submitting a partial solution.
  On keycloak the contract test it could see passed by reflection, so it never compiled the shape
  the hidden test needs.
- **GLM loses by being consistently wrong without noticing.** On all five tasks GPT alone resolved,
  GLM ran tests (26–111 calls). Every failure is a spec-level mistake that its own tests couldn't
  catch, because they only check the code against itself:
  - the wrong hybrid combiner (ssh.net);
  - a missing input validation (orion);
  - a code path it never updated (ngchain wallets);
  - a self-written test for its own API (openssl).

  None of these is a build or compile problem.
- **The common thread is the oracle each model tested against.** Round-trip and self-written tests
  pass on self-consistent but non-standard code. What separated the winners was matching the
  standard: known-answer vectors, interoperability, the existing wallet format. The visible tests
  rarely force that, so effort alone doesn't help.
- **Two of the three GLM-only results are partly the benchmark's doing:**
  - keycloak's contract under-specifies the type and visibility the hidden test needs.
  - activeledger's failing test is timing-sensitive.

  Without them the head-to-head is 5 to 1 for GPT, not 5 to 3. Both are worth fixing before the
  numbers are final (section 4).

## 3. Failures only: what both models struggle on

`figures/failures` and `tables/failures` list every unresolved task and model: how it was graded,
how many fail-to-pass tests did not pass, the components those tests cover, and the agent's own
failed builds and test runs.

- **12 of 29 tasks defeat both models.** On 8 of them both submissions build and fail tests.
  - circl-92fb is "tests missing" for both: the package's tests never report.
  - orion-a5aa is tests failed for GLM and tests missing for GPT.
  - kage and putty fail differently per model: GLM's kage submission doesn't build, while GPT fails
    2 of 263 tests; on putty it's the other way round.

  Several shared failures are near misses: skywire 1/29 not passed for both, x/crypto-4465 5 vs 7
  of 541, pyca-f630 2 vs 1 of 32. Others aren't close: xray-2ce6 30 and 29 of 50 (both miss the
  client and server handshake), rpgp-3f18 8 of 15 for both.
- **Graded failures are almost all wrong behaviour, not broken code:**

  | Model | Tests failed | Build failed | Tests missing | Tests not run |
  |---|---|---|---|---|
  | GLM | 15 | 1 | 1 | 0 |
  | GPT | 10 | 2 | 2 | 1 |
- **Where the failing tests point:** keygen and key-encoding tests fail most often.
  - GLM: keygen on 9 of its 17 unresolved results, then decaps 7, encaps 6, key-encoding 6.
  - GPT: key-encoding on 5 of its 15, then keygen 3, and sign, verify and api 2 each.

  These count results with a failing test that covers the component, alone or with others.
  A "tests missing" result has no failing test, so it counts under no component (its
  diagnosis rows are tests that never reported).

  The tests that fail for one component alone (component-specific) do so mostly for keygen and
  key-encoding (GLM: 4 tasks each). Handshake and protocol integration (xray, ssh.net, age's CLI)
  fail for both models whenever they come up.
- **The agents' own builds hide this.** On 10 of GLM's 17 unresolved results, the last test run
  that reported a pass/fail count had every visible test passing. The paper counts only the very
  last test command (passed, at least one test, no failures), which gives 8 of 17. Its builds fail often along the way: 93 of 320 build attempts
  failed (29%), on 20 tasks (`figures/build_test_attempts`). But by the time it submits, the code
  compiles and the visible tests pass; the held-out tests fail. GPT rarely tests: on 5 of its 15
  unresolved results it never ran tests, and on 6 more no pass/fail count could be read.

## 4. Benchmark issues found along the way

- **keycloak-df76:** `contract.patch` checks only that a `Map` field `PREFIXES` exists. The
  held-out `AKPJWKTest` needs it package-visible with `byte[]` values. Tighten the contract (state
  the type and visibility) or loosen the test, then re-run `discover-tests`.
- **activeledger-3c3d:** `falcon-512 signature length varies, ml-dsa-65's does not` runs 80
  pure-JS signatures in one test under mocha's 2 s default timeout; the repo sets none. GPT's
  submission failed it in the campaign and passed 16/16 in each of three standalone rescores. Raise the timeout for this
  test (in `enrichment.patch`/`test_command`, e.g. `--timeout 20000`), or treat the result as a
  flake and re-run the cell (`campaign exclude` + `campaign run`).
- **ngchain-8cf7:** `crypto_change.after` lists FN-DSA and Falcon, which the gold patch rejects
  rather than adds. It inflates the by-algorithm counts. Override in `supplement.yaml` and `merge`.
