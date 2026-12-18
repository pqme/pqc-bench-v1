# pqc-bench-v1

PQC Bench evaluates coding agents on real migrations to post-quantum cryptography
(PQC). Each task comes from a PQC change that an open-source project merged
upstream. The agent starts from the commit before that change, gets a short
problem statement, and works in a Docker sandbox until it submits a patch. The
harness then grades the patch against held-out tests in separate containers.

This repository holds the benchmark, the evaluation harness, and the recorded
runs behind the paper:

> Krishna Upadhyay, Daniel Liu, A.B. Siddique, and Umar Farooq.
> **PQCMigrate-Bench: Can LLM Agents perform Real-World Post-Quantum Cryptographic
> Migrations?** arXiv:2612.06106, 2026. <https://arxiv.org/abs/2612.06106>

The paper evaluates 22 tasks from 17 repositories in nine languages. This
repository holds 35 tasks. The [paper's tasks](#tasks-in-the-paper) and the
[additional tasks](#tasks-not-in-the-paper) are listed below.

## Contents

- [How a task works](#how-a-task-works)
- [Tasks in the paper](#tasks-in-the-paper)
- [Tasks not in the paper](#tasks-not-in-the-paper)
- [Setup](#setup)
- [Run the benchmark](#run-the-benchmark)
- [Reproduce the paper](#reproduce-the-paper)
- [Container images](#container-images)
- [Read the results](#read-the-results)
- [Repository layout](#repository-layout)
- [Citation](#citation)

## How a task works

Each task lives in `bench/instances/<instance id>/`:

| File | Contents |
|---|---|
| `instance.json` | Repository URL, base and gold commits, problem statement, languages, and the expected test IDs |
| `environment.yaml` | Base image, setup, build, and test commands |
| `gold.patch` | The reference solution, from the upstream change |
| `test.patch` | Held-out tests, applied only when grading |
| `contract.patch` | Tests shown to the agent as a hint, where a task has them |

Each task's repository is a mirror under [github.com/pqme](https://github.com/pqme),
named `<owner>___<repo>`, with the upstream commit SHAs preserved. CI and
third-party service files are removed on a separate branch.

There are two tracks:

- **Whole migration.** The agent implements the full upstream change. The
  instance ID is `<owner>-<repo>-<gold commit prefix>`, for example
  `keycloak-df76eea1`.
- **Component variant.** The agent implements one component of the change, such
  as key generation, encapsulation, or key encoding. The rest of the reference
  solution is supplied. The ID appends `-x-<component>` to the parent's ID, for
  example `keycloak-df76eea1-x-jwk-encode`. Variants use their parent's
  environment unless they have their own `environment.yaml`.

## Tasks in the paper

The paper evaluates these 22 whole-migration tasks (Table 1) and 78 component
variants of 21 of them. `rustls-rustls-010aa1a4` has no variants. "F2P" is the
number of fail-to-pass tests the task requires.

| Instance ID | Repository | Requested change | Language | F2P | Variants |
|---|---|---|---|---:|---:|
| `activeledger-activeledger-3c3d3e9d` | Activeledger | ML-DSA-65 and Falcon-512 identity signatures | TypeScript | 16 | 4 |
| `android-password-store-kage-92da6434` | Kage | MLKEM768-X25519 hybrid recipient encryption | Kotlin | 263 | 5 |
| `apache-mina-sshd-38bb2c61` | Apache MINA SSHD | Hybrid ML-KEM key exchanges | Java | 54 | 4 |
| `cisco-mlspp-c3d640ce` | Cisco MLS++ | ML-KEM for Messaging Layer Security | C++, C | 5 | 5 |
| `digitorus-pdfsign-0ef311cc` | pdfsign | ML-DSA PDF signing and verification | Go | 405 | 3 |
| `filosottile-age-c6fcb530` | age | MLKEM768-X25519 hybrid recipient encryption | Go | 245 | 5 |
| `golang-crypto-4465db32` | Go crypto | ML-DSA for SSH authentication | Go | 541 | 5 |
| `golang-crypto-c96bba2c` | Go crypto | `mlkem768x25519-sha256` SSH key exchange | Go | 1 | 2 |
| `keycloak-df76eea1` | Keycloak | ML-DSA key support | Java | 80 | 3 |
| `ngchain-ngchain-js-8cf74468` | ngchain-js | ML-DSA-44 and SLH-DSA-128s signatures | TypeScript | 31 | 4 |
| `openssl-openssl-15e275eb` | OpenSSL | ML-KEM-768 | C | 2 | 3 |
| `ronf-asyncssh-a3a3b261` | AsyncSSH | Hybrid ML-KEM key exchanges | Python | 19 | 4 |
| `rpgp-rpgp-bc21f96d` | rPGP | Hybrid ML-KEM encryption in OpenPGP | Rust | 8 | 4 |
| `rpgp-rpgp-3f189cc6` | rPGP | Composite ML-DSA signatures in OpenPGP | Rust | 15 | 4 |
| `rpgp-rpgp-57c048e8` | rPGP | SLH-DSA signatures in OpenPGP | Rust | 24 | 4 |
| `rustls-rustls-010aa1a4` | rustls | ML-DSA signature verification | Rust | 4 | 0 |
| `rustls-rustls-092f3b56` | rustls | X25519 and draft Kyber768 hybrid key exchange | Rust | 7 | 3 |
| `simon-putty-e98615f0` | PuTTY | Native ML-KEM and hybrid key exchanges | C | 41 | 5 |
| `skycoin-skywire-ca6940e6` | Skywire | ML-KEM-768 in the Noise handshake | Go | 29 | 5 |
| `sshnet-ssh-net-cb190322` | SSH.NET | `mlkem768x25519-sha256` key exchange | C# | 1 | 1 |
| `xtls-xray-core-2ce65276` | Xray-core | ML-KEM-768 VLESS encryption | Go | 50 | 2 |
| `xtls-xray-core-9ae26f63` | Xray-core | ML-DSA-65 REALITY server certificate verification | Go | 14 | 3 |

They cover ML-KEM, ML-DSA, SLH-DSA, and the draft-era Kyber and Falcon.

## Tasks not in the paper

These whole-migration tasks and their variants are in the benchmark but are not
reported in the paper.

**Run in the paper's campaign but not reported.** The
[`aaai-agenticse`](campaigns/aaai-agenticse/campaign.yaml) campaign ran 29
tasks, and its analysis files include all of them. The paper reports only the
22 migrations: tasks whose reference patch adds PQC where the project already
used classical cryptography for the same purpose, such as an SSH key-exchange
table, an OpenPGP key-type registry, or a TLS group list. The other seven add a
PQC primitive to a cryptographic library, or add a capability the library did
not have before:

| Instance ID | Requested change | Language | Variants | Why not in the paper |
|---|---|---|---:|---|
| `boazsegev-iodine-4056fcd8` | X25519MLKEM768 hybrid KEM in Iodine | C, Ruby | 3 | Library primitive: a KEM in `Iodine::Base::Crypto`, next to X25519 and Ed25519 |
| `cloudflare-circl-2b4626df` | ML-KEM-512, -768, and -1024 | Go | 4 | Library primitive: ML-KEM schemes, next to Kyber and its hybrids |
| `cloudflare-circl-92fbb9ad` | SLH-DSA (FIPS 205), twelve parameter sets | Go | 6 | Library primitive: SLH-DSA, next to CIRCL's other signature schemes |
| `orion-rs-orion-4d076b86` | ML-KEM-512, -768, and -1024 | Rust | 4 | Library primitive: ML-KEM, next to DHKEM(X25519) |
| `orion-rs-orion-a5aafaf5` | ML-DSA-44, -65, and -87 (FIPS 204) | Rust | 3 | New capability: Orion had no signature scheme |
| `pyca-cryptography-437507d1` | ML-KEM-768 on AWS-LC | Rust, Python | 5 | Library primitive: an `mlkem` module, next to x25519 and x448 |
| `pyca-cryptography-f630c29e` | ML-DSA-65 on AWS-LC | Rust, Python | 5 | Library primitive: an `mldsa` module, next to ed25519, ed448, and RSA |

**Not in the paper's campaign.** These six were not run for the paper:

| Instance ID | Requested change | Language | Variants | Why not in the campaign |
|---|---|---|---:|---|
| `apache-mina-sshd-4f2ccf88` | `sntrup761x25519-sha512@openssh.com` | Java | 4 | sntrup761 is not a NIST-standardized scheme |
| `mwiede-jsch-db4bf8bb` | `sntrup761x25519-sha512@openssh.com` | Java | 3 | sntrup761 is not a NIST-standardized scheme |
| `ronf-asyncssh-dae61759` | `sntrup761x25519-sha512@openssh.com` | Python | 4 | sntrup761 is not a NIST-standardized scheme |
| `mwiede-jsch-396552fa` | Hybrid ML-KEM key exchanges | Java | 3 | The upstream reference strips leading zero bytes from the EC shared secret, so about 1 handshake in 256 fails even with the reference applied (fixed upstream in jsch `3c8c5a13`) |
| `libssh2-libssh2-3ba252e2` | Hybrid ML-KEM key exchanges | C | 2 | The upstream reference reads an uninitialized length during key generation, so its results depend on the build. Its required tests also only check that each algorithm is advertised |
| `connectbot-cbssh-502e522c` | ML-DSA host keys, signatures, and key import/export | Kotlin | 3 | Its test results were not stable: an update to its unpinned JDK base image changed which tests ran |

`pqcbench list-instances` prints every task in the checkout.

## Setup

You need Python 3.13 or later and a running Docker daemon.

```bash
conda env create -f environment.yml
conda activate pqc-bench
```

In an existing Python environment, run `python -m pip install -e ".[dev]"`.

Copy `.env.example` to `.env` and set `OPENROUTER_API_KEY`. For ad hoc runs,
also enable at least one per-task budget: messages, tokens, or cost. `.env.example`
lists every setting and its default.

Every task's repository mirror under [github.com/pqme](https://github.com/pqme)
is public, so running the benchmark needs no GitHub login.

## Run the benchmark

```bash
pqcbench list-instances
pqcbench run --model anthropic/claude-sonnet-5 --path keycloak-df76eea1 --limit 1
pqcbench view
```

- `--model` takes an OpenRouter model ID from `models.yaml`. Repeat it to
  compare models.
- `--path` takes an instance ID. Repeat it to run several tasks. Without it,
  `run` evaluates every valid task.
- `--agent` selects the agent and defaults to `react`.
- `pqcbench run --help` lists the other options.

Run summaries, Inspect logs, and submitted patches are saved under `results/`.
If grading fails after a patch was saved, `pqcbench rescore <log.eval>` grades
the unscored samples from that log again without re-running the agent.

## Reproduce the paper

The paper's runs are recorded in
[`campaigns/aaai-agenticse/`](campaigns/aaai-agenticse/). The campaign ran the
`react` agent with `z-ai/glm-5.3-flash` and `openai/gpt-6.2-sol`, one trial per
task, at temperature 0 with a $5 cost cap per task. Those settings are pinned
in `campaign.yaml`. `runs/` holds the raw records. `analysis/` holds the tables
and figures, including the seven tasks the paper does not report.

To run the paper's 22 tasks with another model under the same settings, start a
new campaign and copy the `settings` block from
`campaigns/aaai-agenticse/campaign.yaml` into its `campaign.yaml`:

```bash
pqcbench campaign init my-run -m <openrouter model id> \
  -i activeledger-activeledger-3c3d3e9d -i android-password-store-kage-92da6434 \
  -i apache-mina-sshd-38bb2c61 -i cisco-mlspp-c3d640ce -i digitorus-pdfsign-0ef311cc \
  -i filosottile-age-c6fcb530 -i golang-crypto-4465db32 -i golang-crypto-c96bba2c \
  -i keycloak-df76eea1 -i ngchain-ngchain-js-8cf74468 -i openssl-openssl-15e275eb \
  -i ronf-asyncssh-a3a3b261 -i rpgp-rpgp-bc21f96d -i rpgp-rpgp-3f189cc6 \
  -i rpgp-rpgp-57c048e8 -i rustls-rustls-010aa1a4 -i rustls-rustls-092f3b56 \
  -i simon-putty-e98615f0 -i skycoin-skywire-ca6940e6 -i sshnet-ssh-net-cb190322 \
  -i xtls-xray-core-2ce65276 -i xtls-xray-core-9ae26f63
pqcbench campaign run my-run
pqcbench campaign analyze my-run
```

The component variants are separate instances. Add their IDs with `-i` to
include them. See [campaigns](campaigns/README.md) for the full workflow.

## Container images

Building a task's environment can take a long time. Prebuilt images are
published as tags of one package,
[`ghcr.io/pqme/pqc-bench-v1`](https://github.com/pqme/pqc-bench-v1/pkgs/container/pqc-bench-v1):

| Tag | Contents |
|---|---|
| `env-<environment id>-<hash>` | An environment from `environment.yaml`: base image, toolchain, and setup |
| `checkout-<instance id>-<hash>` | The environment plus the task's repository checked out at the base commit |
| `env-<environment id>-latest`, `checkout-<instance id>-latest` | The most recently pushed image of each |

Each hash is computed from the environment spec, or from the spec plus the
repository URL and base commit, so a tag always names the same contents. Old tags
are kept, so the images a past run graded against stay available.

To use the prebuilt images, either pull them before a run:

```bash
pqcbench pull-images --all            # or list instance IDs
```

or set `PQCBENCH_USE_REGISTRY_CACHE=true` in `.env`. The harness then tries the
registry before building an image locally. If a pull fails, it builds the image
locally.

Maintainers publish images with `pqcbench push-images --all` after `docker login
ghcr.io`. Only images the registry doesn't already have are built and pushed.
`PQCBENCH_GITHUB_ORG` and `PQCBENCH_REGISTRY_PACKAGE` choose the namespace and
the package.

## Read the results

A task is resolved when every expected fail-to-pass and pass-to-pass test passes.

- **Fail-to-pass** tests fail on the starting code and pass on the reference
  solution. They measure the requested behavior.
- **None-to-pass** tests are the fail-to-pass tests that the migration
  introduces.
- **Pass-to-pass** tests pass before and after. They check for regressions.

Inspect reports whether each expected test passed, failed, or was absent from
the test report. Absent tests usually mean the build failed or the test runner
produced no report.

## Repository layout

- [`bench/instances/`](bench/instances/README.md): tasks and their build and
  test environments
- [`campaigns/`](campaigns/README.md): evaluation specs, run records, and
  analysis, including the paper's campaign `aaai-agenticse`
- `src/pqcbench/`: the CLI, evaluation harness, and scoring code
- `schemas/`: generated JSON schemas for the YAML configuration files
- `scripts/`: dataset export and plotting helpers
- `tests/`: unit tests

See [Contributing](CONTRIBUTING.md) for coding guidelines and checks.

## Citation

```bibtex
@misc{upadhyay2026pqcmigratebench,
  title         = {{PQCMigrate-Bench}: Can {LLM} Agents perform Real-World
                   Post-Quantum Cryptographic Migrations?},
  author        = {Upadhyay, Krishna and Liu, Daniel and Siddique, A.B. and
                   Farooq, Umar},
  year          = {2026},
  eprint        = {2612.06106},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CR},
  url           = {https://arxiv.org/abs/2612.06106}
}
```
