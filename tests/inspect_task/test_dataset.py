"""Unit tests for `pqcbench.inspect_task.dataset`: system/user prompt construction, and
`_slug`'s filesystem-safe id mangling."""

from __future__ import annotations

from pqcbench.inspect_task.dataset import _slug, _system_prompt, _user_prompt
from pqcbench.schema import Environment, Instance, MigrationBucket

_SHA_A = "a" * 40
_SHA_B = "b" * 40


def _env(*, build_command: str | None = "mvn -q install") -> Environment:
    return Environment(
        id="java17-maven",
        description="Java 17 + Maven",
        base_image="maven:3.9-eclipse-temurin-17",
        build_command=build_command,
        test_command="mvn -q test",
        workdir="/workspace",
    )


def _prompt(env: Environment) -> str:
    return _system_prompt(env)


def test_system_prompt_states_the_real_repo_path() -> None:
    # Must be read off env.workdir, not a hardcoded "/workspace/repo" guess — a different
    # Environment's workdir must produce a different (still accurate) path.
    prompt = _prompt(_env())
    assert "/workspace/repo" in prompt

    other_env = _env().model_copy(update={"workdir": "/srv/build"})
    other_prompt = _prompt(other_env)
    assert "/srv/build/repo" in other_prompt
    assert "/workspace/repo" not in other_prompt


def test_system_prompt_states_no_network_access() -> None:
    prompt = _prompt(_env())
    assert "Network access: none" in prompt


def test_system_prompt_warns_off_git_history_commands() -> None:
    prompt = _prompt(_env())
    assert "git log" in prompt
    assert "git show" in prompt
    assert "git blame" in prompt


def test_system_prompt_keeps_agent_inside_repo_and_fetched_dependencies() -> None:
    # Live-observed failure mode: an agent reverse-engineering /usr/bin/ssh for 100+ turns
    # looking for a protocol detail it had no way to find offline.
    prompt = _prompt(_env())
    assert "dependencies already fetched" in prompt
    assert "/usr/bin/*" in prompt
    assert "make the most reasonable choice" in prompt


def test_system_prompt_asks_for_a_scoped_change() -> None:
    # A live-observed failure mode: an agent modifying code unrelated to the task,
    # apparently treating a shown reference example as a template to rewrite from.
    prompt = _prompt(_env())
    assert "smallest change that" in prompt
    assert "leave every other file" in prompt


def test_system_prompt_includes_build_command_when_present() -> None:
    prompt = _prompt(_env(build_command="mvn -q install"))
    assert "mvn -q install" in prompt


def test_system_prompt_omits_build_command_hint_when_env_has_none() -> None:
    prompt = _prompt(_env(build_command=None))
    assert "(none configured for this instance)" in prompt


def test_system_prompt_has_no_numeric_budget() -> None:
    # The agent has no tool that reports its own running token/message/cost usage back to
    # it, so a concrete number it can't check itself against is dead weight — the actual
    # limits are still enforced at the Task level (task.py's message_limit/token_limit/
    # cost_limit), just not restated as numbers here. Only a plain economy instruction,
    # and no reference to "how much is left" (the agent has no way to check that either).
    prompt = _prompt(_env())
    assert "max_turns" not in prompt
    assert "max_total_tokens" not in prompt
    assert "max_cost_usd" not in prompt
    assert "running low on budget" not in prompt
    assert "small, strict budget" in prompt
    assert "smallest output" in prompt


def test_system_prompt_omits_setup_commands() -> None:
    # Setup steps already ran with network access before the agent's turn starts — nothing
    # for the agent to act on, so listing them is pure prompt noise, deliberately dropped.
    env = _env().model_copy(update={"setup_commands": ["go install gotest.tools/gotestsum@latest"]})
    prompt = _prompt(env)
    assert "go install gotest.tools/gotestsum@latest" not in prompt
    assert "Setup" not in prompt


def test_system_prompt_omits_unlisted_tool_assumption() -> None:
    # This prompt never lists installed tools/runtimes, so an instruction like "don't
    # assume a tool beyond what's listed above" would refer to an empty list — moot.
    prompt = _prompt(_env())
    assert "runtime" not in prompt.lower()


def test_system_prompt_forbids_dependency_file_changes() -> None:
    prompt = _prompt(_env())
    assert "dependency manifest or lock file" in prompt
    assert "Cargo.toml" in prompt
    assert "go.mod" in prompt


def test_system_prompt_lists_only_known_commands_as_cached() -> None:
    prompt = _prompt(_env(build_command="mvn -q install"))
    assert "mvn -q install" in prompt
    assert "mvn -q test" in prompt
    assert "mvn clean" not in prompt
    assert "any other command, goal, flag, or profile" in prompt


def test_system_prompt_states_test_file_rule_first() -> None:
    # A live run where the agent modified a test file despite the (advisory-only, see
    # patch_scorer.strip_test_changes for the real enforcement) prose warning prompted
    # moving this to Rule #1, ahead of every environment fact, instead of the last line of
    # a long flat fact block.
    prompt = _prompt(_env())
    rule = "Never modify, delete, or rename an existing test"
    assert prompt.index(rule) < prompt.index("## Environment")


def test_system_prompt_allows_own_tests_only_in_new_test_files_that_are_discarded() -> None:
    """The prompt must match the scorer (patch_scorer.strip_test_changes): existing tests
    are off limits, own tests go in new test files, and test file changes are discarded."""
    prompt = _prompt(_env())
    for words in (
        "whether it is in a test file or inside a source file",
        "put them in new test files, never inside a source file",
        "are discarded before grading",
        "remove your test additions before you submit",
    ):
        assert words in prompt


def test_user_prompt_omits_dependency_section_when_unset() -> None:
    prompt = _user_prompt(_instance(), contract_reference="", dependency_patch_text="")
    assert "dependency" not in prompt.lower()


def test_user_prompt_shows_dependency_manifest_diff_when_set() -> None:
    manifest_block = (
        "diff --git a/Cargo.toml b/Cargo.toml\n"
        "index 1111111..2222222 100644\n"
        "--- a/Cargo.toml\n"
        "+++ b/Cargo.toml\n"
        "@@ -1 +1,2 @@\n"
        " [dependencies]\n"
        '+aws-lc-rs = "1.6"\n'
    )
    prompt = _user_prompt(_instance(), contract_reference="", dependency_patch_text=manifest_block)
    assert "aws-lc-rs" in prompt
    assert "already applied to your checkout" in prompt


def test_user_prompt_excludes_lock_file_from_dependency_section() -> None:
    # extract_dependency_manifest_patch (called inside _user_prompt) drops lock files —
    # they're autogenerated noise, not something a human/agent needs to read.
    lock_only = (
        "diff --git a/Cargo.lock b/Cargo.lock\n"
        "index 1111111..2222222 100644\n"
        "--- a/Cargo.lock\n"
        "+++ b/Cargo.lock\n"
        "@@ -1 +1,2 @@\n"
        " version = 3\n"
        '+checksum = "deadbeef"\n'
    )
    prompt = _user_prompt(_instance(), contract_reference="", dependency_patch_text=lock_only)
    assert "dependency" not in prompt.lower()


def test_user_prompt_shows_instance_dependency_paths_extra_manifest() -> None:
    # A per-instance dependency_paths entry (a build-system file too generic a basename to
    # blanket-match globally, e.g. CMakeLists.txt) must still surface in the dependency
    # section, exactly like a globally-recognized manifest file.
    cmake_block = (
        "diff --git a/lib/hpke/CMakeLists.txt b/lib/hpke/CMakeLists.txt\n"
        "index 1111111..2222222 100644\n"
        "--- a/lib/hpke/CMakeLists.txt\n"
        "+++ b/lib/hpke/CMakeLists.txt\n"
        "@@ -1 +1,2 @@\n"
        " target_link_libraries(hpke PUBLIC bytes)\n"
        "+target_link_libraries(hpke PRIVATE oqs)\n"
    )
    instance = _instance(dependency_paths=("lib/hpke/CMakeLists.txt",))
    prompt = _user_prompt(instance, contract_reference="", dependency_patch_text=cmake_block)
    assert "oqs" in prompt
    assert "already applied to your checkout" in prompt


def _instance(
    id: str = "some-id",  # pylint: disable=redefined-builtin
    dependency_paths: tuple[str, ...] = (),
) -> Instance:
    from pydantic import HttpUrl

    return Instance(
        id=id,
        repo_url=HttpUrl("https://github.com/o/r"),
        languages=["java"],
        base_commit=_SHA_A,
        gold_commit=_SHA_B,
        gold_patch_path="gold.patch",
        test_patch_path="test.patch",
        problem_statement="Add ML-KEM support.",
        bucket=MigrationBucket.ASSISTED,
        fail_to_pass=["x"],
        dependency_paths=dependency_paths,
    )


def test_slug_replaces_path_separators() -> None:
    assert _slug("openrouter/anthropic/claude-sonnet-5") == "openrouter__anthropic__claude-sonnet-5"
