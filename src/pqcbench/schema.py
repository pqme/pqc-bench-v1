"""Data model for the pqc-bench dataset.

Two record types make up the frozen benchmark:

- `Environment` (`bench/instances/<id>/environment.yaml`): a build/test recipe (base image,
  setup/build/test commands) colocated with the instance it belongs to. In practice, real
  migrations differ enough in build tooling — even within one language — that this never
  ended up shared across instances (see `authoring/environments.py`'s module docstring),
  so it's authored per instance rather than referenced by a foreign-key `env_id` into a
  shared `bench/environments/` pool, which is what this repo did originally.
- `Instance` (`bench/instances/*.json`): one scoreable benchmark item — a repo pinned at
  `base_commit`, the real migration split into a `gold_patch` (what the agent must reproduce)
  and a held-out `test_patch` (what grades it), plus the FAIL_TO_PASS/PASS_TO_PASS test IDs
  that define success. This mirrors SWE-bench's instance shape.

A third, `ComponentSpec` (`bench/instances/<id>/components.yaml`), lists the parts of a
whole-migration instance's gold patch that can be withheld one at a time. Each part yields a
*component variant*: an `Instance` with `parent_id` set, whose agent re-implements just that
part while the rest of the gold patch is provided. Whole-migration instances have
`parent_id is None`; the two kinds are reported separately.

All of these are pydantic models so the JSON Schema (`Instance.model_json_schema()`) and runtime
validation come from the same source of truth — kept as one one design rule after seeing
schema/scorer field-name drift bite an earlier version of a similar benchmark.
"""

from __future__ import annotations

import json
import re
from enum import Enum

from pydantic import BaseModel, ConfigDict, Field, HttpUrl, model_validator

_ID_RE = re.compile(r"^[a-z0-9]+(-[a-z0-9]+)*$")
_SHA_RE = re.compile(r"^[0-9a-f]{40}$")


class MigrationBucket(str, Enum):
    """What kind of migration an instance is, by how much of it is substitution and where the
    algorithm itself comes from.

    Borrowed from prior PQC-migration corpora, where every real migration observed used a
    hybrid-alongside transition (classical algorithm kept, PQC algorithm added next to it)
    rather than a straight rip-and-replace — worth tracking per instance rather than assuming.
    Two questions decide it: where does the PQC primitive come from (a dependency, the
    standard library or a vendored copy, versus code written in the change), and does the
    change decide a protocol, format or architecture (or just plug into an existing
    extension point)?

    - `MECHANICAL`: the primitive already exists; the change adds a registration, mapping or
      thin binding at existing call sites, with no new wire format, handshake or abstraction.
    - `ASSISTED`: needs judgment but follows a defined shape: a new key or signature format
      from a spec, a new class family, a refactor to fit one algorithm.
    - `REDESIGN`: restructures a protocol, handshake or subsystem (a new wire format,
      negotiation, or a generic framework replacing algorithm-specific code); a mechanical
      swap can't be correct.
    - `NATIVE`: the change implements the algorithm itself (the lattice, hash-based or field
      arithmetic) rather than calling a library, standard-library package or provider. The
      standard fixes the design, so it's neither a substitution nor a redesign, and it's
      a different task from the others: marked separately so it can be reported on, or left
      out, on its own.
    """

    MECHANICAL = "mechanical"
    ASSISTED = "assisted"
    REDESIGN = "redesign"
    NATIVE = "native"


class CryptoChange(BaseModel):
    """The classical/PQC primitives an instance's migration is expected to touch.

    Free-text algorithm identifiers (e.g. "RSA-2048", "ML-KEM-768") rather than a closed
    enum: the primitive landscape (hybrid KEMs, per-provider naming) moves faster than a
    fixed vocabulary could track, and this field is descriptive metadata, not something the
    scorer pattern-matches against.
    """

    model_config = ConfigDict(extra="forbid")

    before: list[str] = Field(default_factory=list)
    after: list[str] = Field(default_factory=list)


class SplitProvenance(BaseModel):
    """Marks an instance whose `base_commit` and/or `gold_commit` are synthetic: commits we
    authored in the mirror by splitting one real upstream change into several, not commits
    that exist upstream.

    Used when one upstream commit lands more than one migration at once (e.g. multipaz's
    `33790962` adds ML-DSA and ML-KEM together) and each should be its own instance. The
    split follows `PATCH_SPLITTING_GUIDE.md` (adapted from Defects4J's patch-minimization
    rules). Recorded on the instance, not just in commit messages, so a write-up can list
    exactly which instances are real upstream history and which are derived from it.
    """

    model_config = ConfigDict(extra="forbid")

    upstream_base_commit: str = Field(
        description="40-char SHA of the real upstream commit the split starts from (the "
        "upstream change's parent)."
    )
    upstream_gold_commit: str = Field(
        description="40-char SHA of the real upstream commit the change was split out of."
    )
    included: list[str] = Field(
        description="What this instance's gold patch covers, e.g. ['ML-KEM']. Use the same "
        "names as crypto_change."
    )
    excluded: list[str] = Field(
        default_factory=list,
        description="Parts of the upstream change that are not in this instance's gold "
        "patch: either already present at base_commit (an earlier split step) or left out "
        "entirely. E.g. ['ML-DSA'].",
    )
    notes: str = Field(
        default="",
        description="Anything a reader needs to know about the split that the lists above "
        "don't say, e.g. shared code that had to be reshaped so each half compiles alone.",
    )

    @model_validator(mode="after")
    def _check_split(self) -> SplitProvenance:
        for field_name in ("upstream_base_commit", "upstream_gold_commit"):
            value = getattr(self, field_name)
            if not _SHA_RE.match(value):
                raise ValueError(f"{field_name} {value!r} must be a 40-character hex SHA")
        if not self.included:
            raise ValueError("included must name what this instance's gold patch covers")
        return self


class ComponentRole(str, Enum):
    """The part of a cryptographic scheme a component implements, in terms shared across
    algorithms so component results can be compared between instances and models.

    A component's `role` is optional: an instance-specific part (e.g. an FO transform or a
    rejection sampler) has none, and is reported per instance only. Roles are general
    cryptography terms, not names of one instance's functions; when a part is common enough
    among instances to be worth comparing, add its role here. A component that has a role takes
    the role as its `id` (so `keygen` is `keygen` in every instance). The roles are:

    - `KEYGEN`, `ENCAPS`, `DECAPS`: the three KEM operations.
    - `SIGN`, `VERIFY`: the signature operations (key generation is `KEYGEN` here too).
    - `PRIMITIVES`: what the scheme is built from (NTT, sampling, hashing/XOF).
    - `KDF`: deriving or combining key material (HKDF, a hybrid key combiner).
    - `KEY_ENCODING`: serialization, parsing and validation of keys (a wallet format, key
      import, an encoded key in a config).
    - `SIGNATURE_ENCODING`: the wire or storage format of a signature (an envelope that carries
      the signature, the public key and the scheme).
    - `PARAMS`: parameter sets and their validation.
    - `API`: registration or wiring into the host library (provider, trait, enum).
    - `INTEGRATION`: use inside a protocol or format (handshake, certificate, key file).
    """

    KEYGEN = "keygen"
    ENCAPS = "encaps"
    DECAPS = "decaps"
    SIGN = "sign"
    VERIFY = "verify"
    PRIMITIVES = "primitives"
    KDF = "kdf"
    KEY_ENCODING = "key-encoding"
    SIGNATURE_ENCODING = "signature-encoding"
    PARAMS = "params"
    API = "api"
    INTEGRATION = "integration"


def component_variant_id(parent_id: str, component: str) -> str:
    """The id of the component variant of `parent_id` that re-implements `component`.
    `Instance` requires a variant's id to be exactly this, so a variant is recognisable
    from its id and ids can't collide with the parent's. (`-x-` rather than a double dash
    because the id pattern doesn't allow one.)"""
    return f"{parent_id}-x-{component}"


class Component(BaseModel):
    """One part of a parent instance's migration that can be withheld on its own, as one
    entry of the parent's `components.yaml`.

    `hole_patch_path` is a diff applied on top of `base_commit` + `gold_patch` that replaces
    the component's implementation with stubs (signatures kept, bodies unimplemented), so
    everything else in the gold patch still compiles and runs. Reversing it gives the
    component's gold implementation, which is what the variant's agent must write. Which
    tests exercise the component is measured by running the suite with the hole applied
    (`pqcbench discover-tests`), never annotated here.
    """

    model_config = ConfigDict(extra="forbid")

    id: str = Field(description="Stable kebab-case id, e.g. 'keygen' or 'ntt'.")
    role: ComponentRole | None = Field(
        default=None,
        description="What this component does in terms shared across algorithms; leave "
        "unset for a part specific to this instance.",
    )
    description: str = Field(description="What the component covers, in a sentence or two.")
    hole_patch_path: str = Field(
        description="Path, relative to the parent instance directory, of the diff that "
        "stubs this component out of `base_commit` + `gold_patch`."
    )

    @model_validator(mode="after")
    def _check_id(self) -> Component:
        if not _ID_RE.match(self.id):
            raise ValueError(f"id {self.id!r} must be lowercase kebab-case")
        return self


class ComponentSpec(BaseModel):
    """A parent instance's `components.yaml`: the parts of its migration that get their own
    component variants."""

    model_config = ConfigDict(extra="forbid")

    components: list[Component] = Field(min_length=1)

    @model_validator(mode="after")
    def _check_unique(self) -> ComponentSpec:
        for field_name in ("id", "hole_patch_path"):
            values = [getattr(component, field_name) for component in self.components]
            duplicates = sorted({value for value in values if values.count(value) > 1})
            if duplicates:
                raise ValueError(f"duplicate component {field_name}: {duplicates}")
        return self


# Upper bound on `Environment.timeout_seconds`. `docker.client._API_TIMEOUT_SECONDS` must stay
# above it (plus `timeout`'s kill grace): it is also the idle timeout of an exec that prints
# nothing until it ends.
MAX_TIMEOUT_SECONDS = 3 * 3600


class Environment(BaseModel):
    """An isolated build/test recipe for one instance's `environment.yaml`."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(description="Stable kebab-case id, e.g. 'java17-maven'.")
    description: str
    base_image: str = Field(description="Docker image reference, e.g. 'eclipse-temurin:17-jdk'.")
    setup_commands: list[str] = Field(
        default_factory=list,
        description="Run once after checkout, before build (e.g. dependency prefetch).",
    )
    build_command: str | None = None
    test_command: str = Field(
        description="Shell command template to run the test suite. May reference "
        "'{test_ids}' to scope a run to specific FAIL_TO_PASS/PASS_TO_PASS test IDs; "
        "runs the full suite when the template has no such placeholder."
    )
    warmup_command: str | None = Field(
        default=None,
        description="Run instead of test_command for the warm-up while preparing a scoring "
        "or discover-tests image (network still enabled), to cache test-tooling "
        "dependencies the build doesn't fetch. Default: test_command itself, which runs the "
        "whole suite a second time. A cheaper command must fetch everything the real, "
        "network-disabled test run needs, e.g. Maven's `test` goal with a -Dtest filter that "
        "matches nothing (compiles tests and resolves Surefire's provider, runs none). The "
        "agent's sandbox still warms up with test_command.",
    )
    rebuild_command: str | None = Field(
        default=None,
        description="Grading only: the build run with the network off after the submission "
        "and held-out tests are applied, on top of the starting tree build_command already "
        "built. Default: build_command. Set it when build_command fetches (a `git clone`, "
        "`pip install`, `npm ci`) and so can't run offline: it should only rebuild what the "
        "submission changed. It also runs once on the starting tree with the network on, "
        "so whatever it needs (build tools, caches) is in place offline. Not used by "
        "discovery, so not part of the discovery fingerprint or the image tag.",
    )
    workdir: str = "/workspace"
    timeout_seconds: int = Field(
        default=1800,
        gt=0,
        le=MAX_TIMEOUT_SECONDS,
        description="Time limit for each build, warm-up and test-run command in the scoring "
        "and discovery containers (coreutils `timeout`, see `docker.runner._timed_command`). "
        "A scored test run that reaches it is rejected as 'tests_timed_out'.",
    )
    tags: list[str] = Field(default_factory=list, description="e.g. ['java', 'maven'].")
    docker_in_docker: bool = Field(
        default=False,
        description="Run build_command/test_command with a nested Docker daemon available "
        "(privileged container + a cached volume for its /var/lib/docker), for test suites "
        "that themselves spin up containers (e.g. Testcontainers). The nested daemon shares "
        "no network with the outside world beyond what the outer container already has, so "
        "run_tests' network isolation is unaffected; the volume just persists whatever "
        "images get pulled during the network-enabled prepare_instance warm-up so run_tests "
        "never needs to pull anything itself.",
    )

    @model_validator(mode="after")
    def _check_id(self) -> Environment:
        if not _ID_RE.match(self.id):
            raise ValueError(f"id {self.id!r} must be lowercase kebab-case")
        return self


# The `Environment` fields that can actually change what runs in a container — everything
# except `id`/`description`/`tags`, which are purely organizational/human-readable metadata
# a docs pass can reword at any time without touching build/test behavior. Shared by every
# place that needs to detect "did this environment actually change" without false-
# positiving on a reworded description: `authoring.discover.compute_discovery_fingerprint`
# (whether fail_to_pass/none_to_pass/pass_to_pass need re-measuring) and `docker.image`'s
# `env_image_tag`/`base_checkout_image_tag` (whether an image needs rebuilding/re-pushing).
# A real incident already happened once for the former (see that module's docstring) before
# this field list existed at all; centralizing it here means the same fix doesn't have to
# be independently rediscovered for the latter.
FUNCTIONAL_ENVIRONMENT_FIELDS: tuple[str, ...] = (
    "base_image",
    "setup_commands",
    "build_command",
    "test_command",
    "workdir",
    "timeout_seconds",
    "docker_in_docker",
)


def functional_environment_json(env: Environment) -> str:
    """A deterministic (sorted-key) JSON dump of just `env`'s functional fields
    (`FUNCTIONAL_ENVIRONMENT_FIELDS`) — suitable as a hash input for "has this environment's
    actual build/test behavior changed," without the false positives a full `env.
    model_dump_json()` would produce from `id`/`description`/`tags` alone changing."""
    fields = {name: getattr(env, name) for name in FUNCTIONAL_ENVIRONMENT_FIELDS}
    # Only when set, so an environment without one keeps the image tag and discovery
    # fingerprint it had before the field existed.
    if env.warmup_command is not None:
        fields["warmup_command"] = env.warmup_command
    return json.dumps(fields, sort_keys=True)


class Instance(BaseModel):
    """One benchmark item: a classical-to-PQC migration at a single repo commit."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(description="Stable kebab-case id, e.g. 'keycloak-akp-jwk'.")
    repo_url: HttpUrl
    languages: list[str] = Field(
        description="Programming/scripting language(s) the migration touches, e.g. "
        "['java'] or ['rust', 'python'] for a mixed-language repo. Excludes markup/doc/"
        "data formats (Markdown, HTML, YAML, JSON, ...) even when the patch touches one."
    )
    base_commit: str = Field(description="40-char SHA the agent starts from.")
    gold_commit: str = Field(description="40-char SHA the human migration was committed as.")

    gold_patch_path: str = Field(
        description="Path, relative to the instance directory, of the non-test diff the "
        "agent must reproduce. Never shown to the agent."
    )
    test_patch_path: str = Field(
        description="Path, relative to the instance directory, of the held-out test-file "
        "diff applied before scoring. Never shown to the agent; a submitted patch that "
        "touches these same paths is rejected as test-cheating."
    )
    contract_test_path: str | None = Field(
        default=None,
        description="Path, relative to the instance directory, of an optional diff adding "
        "one or more new test files that pin down the API surface (class/method/constant "
        "names) the migration must expose, authored by hand and checked (via `pqcbench "
        "check-contract`) to pass against gold_patch. Never applied to the agent's "
        "checkout or the scoring container and never contributes to fail_to_pass/"
        "none_to_pass/pass_to_pass — it's shown to the agent as reference text only (see "
        "inspect_task._user_prompt), a hint at the intended API shape, not a graded test.",
    )
    enrichment_patch_path: str | None = Field(
        default=None,
        description="Path, relative to the instance directory, of an optional hand-authored "
        "diff adding or strengthening held-out tests beyond what the real migration commit "
        "itself provided — for a migration that added no tests at all, or whose own tests "
        "are too thin to confidently score a PQC re-implementation. Applied together with "
        "test_patch_path (concatenated) before scoring and discover-tests, contributing to "
        "fail_to_pass/none_to_pass/pass_to_pass exactly like test_patch_path. Never shown to "
        "the agent. Deliberately a separate file from test_patch_path, picked up by filename "
        "the same way contract_test_path is, rather than folded into test_patch_path itself: "
        "test_patch_path is regenerated wholesale by `pqcbench resplit` from raw.diff, so "
        "anything hand-authored has to live outside that file to survive a future resplit "
        "run untouched.",
    )

    dependency_paths: tuple[str, ...] = Field(
        default=(),
        description="Extra exact repo-relative paths (beyond the basename-matched global "
        "set in diff_split.DEPENDENCY_MANIFEST_FILENAMES/DEPENDENCY_LOCK_FILENAMES, or the "
        "directory-matched global set in diff_split.DEPENDENCY_DIR_PATTERNS) treated as "
        "dependency-only plumbing for this instance specifically — e.g. a "
        "build-system file whose basename is too generic to blanket-classify across every "
        "instance (a CMakeLists.txt hunk that only wires up a new external library) or a "
        "git-submodule gitlink. Handled exactly like a global dependency file: pre-applied "
        "to the agent's sandbox and the scoring container on its behalf "
        "(diff_split.extract_dependency_patch), shown to the agent as already-applied "
        "reference text, and rejected outright if the agent's own submission touches it.",
    )

    problem_statement: str = Field(description="Task description shown to the agent.")
    bucket: MigrationBucket
    expect_declined: bool = Field(
        default=False,
        description="True for redesign-only instances where no mechanical patch is correct "
        "and the agent should explicitly decline rather than attempt one.",
    )

    fail_to_pass: list[str] = Field(
        default_factory=list,
        description="Test IDs that fail (or don't exist) at base_commit and must pass "
        "after a correct patch. SWE-bench-style F2P — a superset of none_to_pass.",
    )
    none_to_pass: list[str] = Field(
        default_factory=list,
        description="The subset of fail_to_pass that doesn't exist at all at base_commit "
        "(brand-new tests introduced by the migration), as opposed to existing tests that "
        "were merely failing. Purely informational — scoring only cares about fail_to_pass "
        "as a whole — but breaks out N2P from true F2P for reporting, since in a "
        "hybrid-alongside PQC migration most 'failing' tests are actually new ones for the "
        "new algorithm, not fixes to old ones.",
    )
    pass_to_pass: list[str] = Field(
        default_factory=list,
        description="Test IDs that already pass at base_commit and must keep passing "
        "(regression guard).",
    )

    crypto_change: CryptoChange = Field(default_factory=CryptoChange)
    source_url: HttpUrl | None = Field(
        default=None, description="Link to the original PR/commit this instance was derived from."
    )
    upstream_url: str | None = Field(
        default=None,
        description="The original upstream repository `repo_url`'s mirror was made from, "
        "when ingest mirrored it (e.g. `git://git.tartarus.org/simon/putty.git` for "
        "`https://github.com/pqme/simon___putty`). A plain string, not a URL type: an "
        "scp-style `git@host:path` remote is valid here. `None` when `repo_url` is the "
        "upstream itself, or for an instance ingested before this field existed.",
    )
    split_provenance: SplitProvenance | None = Field(
        default=None,
        description="Set when base_commit and/or gold_commit are synthetic commits made by "
        "splitting a real upstream change (see `SplitProvenance`). `None` means both are "
        "real upstream commits.",
    )
    parent_id: str | None = Field(
        default=None,
        description="Set on a component variant: the id of the instance this one was derived "
        "from. The variant has the parent's repo and commits, but starts from `base_commit` "
        "+ the parent's `gold_patch` with one component stubbed out (`hole_patch_path`), and "
        "the agent re-implements only that component. `None` for a whole-migration "
        "instance, so `parent_id is None` is what separates the two kinds.",
    )
    component: str | None = Field(
        default=None,
        description="Set on a component variant: the id of the component (an entry of the "
        "parent's `components.yaml`) the agent must implement. The variant's id is "
        "`component_variant_id(parent_id, component)`.",
    )
    component_role: ComponentRole | None = Field(
        default=None,
        description="The `Component.role` of `component`, copied from the parent's "
        "`components.yaml` by `derive-variant` so reports can group variants by role "
        "without reading the parent. `None` for a component with no role. Only valid on a "
        "variant.",
    )
    hole_patch_path: str | None = Field(
        default=None,
        description="Set on a component variant: path, relative to this instance's "
        "directory, of the diff stubbing `component` out of `base_commit` + `gold_patch` "
        "(the parent's `Component.hole_patch_path`, so usually under `../<parent_id>/`). "
        "Applied to the agent's checkout and the scoring container after the parent's gold "
        "patch. Never shown to the agent as a diff: the stubs it leaves are what it sees.",
    )
    discovery_fingerprint: str | None = Field(
        default=None,
        description="Hash of every authored artifact that defines this instance — "
        "raw_diff+gold_patch+test_patch(+enrichment_patch)+contract_patch+the functional "
        "slice of the Environment spec — at the moment `pqcbench discover-tests` last "
        "computed fail_to_pass/none_to_pass/pass_to_pass for this instance "
        "(`authoring.discover.compute_discovery_fingerprint`) — set only by discover-tests, "
        "never hand-authored. `pqcbench validate` recomputes it from the instance's "
        "current files and flags a mismatch as stale: the recorded fail_to_pass no longer "
        "necessarily reflects this instance as it exists on disk today, since nothing "
        "re-runs discover-tests automatically when any of those change after the fact. "
        "`None` means discover-tests hasn't been (re-)run since this field was introduced, "
        "so freshness can't be checked yet.",
    )
    last_pushed_discovery_fingerprint: str | None = Field(
        default=None,
        description="The `discovery_fingerprint` value this instance had the last time "
        "`pqcbench push-images` actually ran for it — set only by push-images, never "
        "hand-authored. Purely informational bookkeeping, not a gate on whether an image "
        "gets rebuilt/pushed: that's already handled correctly and independently by "
        "`docker/image.py`'s own content-hashed image tags (`env_image_tag`/"
        "`base_checkout_image_tag`), which aren't affected by `gold_patch`/`test_patch`/"
        "`contract_patch` at all — those get applied fresh at runtime on top of the "
        "checkout, for every consumer, rather than baked into either pushed image. This "
        "field instead answers a different question — 'has this instance's authored "
        "content changed since we last considered it for a push' — surfaced as a note in "
        "`push-images`'s output when it differs from the current `discovery_fingerprint`, "
        "so a genuinely-changed-but-not-yet-rediscovered instance (e.g. a `contract.patch` "
        "edit, or an `environment.yaml` edit before `discover-tests` has been re-run) isn't "
        "silently missed just because neither pushed image's own bytes happened to change.",
    )

    @model_validator(mode="after")
    def _check_ids_and_shas(self) -> Instance:
        if not _ID_RE.match(self.id):
            raise ValueError(f"id {self.id!r} must be lowercase kebab-case")
        for field_name in ("base_commit", "gold_commit"):
            value = getattr(self, field_name)
            if not _SHA_RE.match(value):
                raise ValueError(f"{field_name} {value!r} must be a 40-character hex SHA")
        if not self.expect_declined and not self.fail_to_pass:
            raise ValueError(
                "fail_to_pass must be non-empty unless expect_declined=True "
                "(an instance with nothing to fail-to-pass and no expected decline has no "
                "success criterion)"
            )
        if self.expect_declined and self.fail_to_pass:
            raise ValueError("expect_declined instances must not set fail_to_pass")
        extra_n2p = set(self.none_to_pass) - set(self.fail_to_pass)
        if extra_n2p:
            raise ValueError(
                f"none_to_pass must be a subset of fail_to_pass; not in fail_to_pass: "
                f"{sorted(extra_n2p)}"
            )
        split = self.split_provenance
        # false positive: pylint infers `split_provenance` as a pydantic FieldInfo
        # pylint: disable=no-member
        if split is not None and (self.base_commit, self.gold_commit) == (
            split.upstream_base_commit,
            split.upstream_gold_commit,
        ):
            # pylint: enable=no-member
            raise ValueError(
                "split_provenance is set but base_commit and gold_commit are the upstream "
                "commits themselves; nothing was split, so leave split_provenance unset"
            )
        return self

    @model_validator(mode="after")
    def _check_component_variant(self) -> Instance:
        """`parent_id`, `component` and `hole_patch_path` are set together or not at all;
        `component_role` only makes sense alongside them."""
        if self.parent_id is None:
            stray = [
                name
                for name in ("component", "component_role", "hole_patch_path")
                if getattr(self, name) is not None
            ]
            if stray:
                raise ValueError(f"{', '.join(stray)} set without parent_id")
            return self
        missing = [name for name in ("component", "hole_patch_path") if getattr(self, name) is None]
        if missing:
            raise ValueError(f"parent_id is set, so {', '.join(missing)} must be set too")
        assert self.component is not None  # narrowed by the check above
        for field_name, value in (("parent_id", self.parent_id), ("component", self.component)):
            if not _ID_RE.match(value):
                raise ValueError(f"{field_name} {value!r} must be lowercase kebab-case")
        expected_id = component_variant_id(self.parent_id, self.component)
        if self.id != expected_id:
            raise ValueError(
                f"a component variant's id must be {expected_id!r} (parent_id + '-x-' + "
                f"component), got {self.id!r}"
            )
        if self.expect_declined:
            raise ValueError("a component variant must not be expect_declined")
        return self
