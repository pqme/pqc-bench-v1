"""Tests for the variant-aware campaign analysis: the two tracks are never pooled, and a
parent's result can be read beside its components'."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from pydantic import HttpUrl

from pqcbench.campaign import (
    Campaign,
    Exclusion,
    add_exclusion,
    load_exclusions,
    load_results,
    summarize_campaign,
    write_analysis,
)
from pqcbench.campaign_tracks import (
    compositional_rows,
    has_components,
    instance_track,
    profile_rows,
    role_rows,
    track_columns,
)
from pqcbench.schema import ComponentRole, Instance, MigrationBucket

_SHA_A = "a" * 40
_SHA_B = "b" * 40
SETTINGS: dict[str, Any] = {
    "temperature": 0.0,
    "max_output_tokens_per_turn": 16384,
    "max_tool_output_bytes": 4096,
    "bash_timeout_seconds": 300,
    "enable_compaction": False,
    "max_agent_messages": None,
    "max_per_instance_tokens": None,
    "max_agent_cost_usd": 2.0,
}


def _instance(id_: str, parent: str | None = None, role: ComponentRole | None = None) -> Instance:
    fields: dict[str, Any] = {}
    if parent:
        component = id_.removeprefix(f"{parent}-x-")
        fields = {
            "parent_id": parent,
            "component": component,
            "component_role": role,
            "hole_patch_path": f"../{parent}/holes/{component}.patch",
        }
    return Instance.model_validate(
        {
            "id": id_,
            "repo_url": HttpUrl("https://github.com/o/r"),
            "languages": ["rust"],
            "base_commit": _SHA_A,
            "gold_commit": _SHA_B,
            "gold_patch_path": "gold.patch",
            "test_patch_path": "test.patch",
            "problem_statement": "Add ML-KEM.",
            "bucket": MigrationBucket.NATIVE,
            "fail_to_pass": ["t"],
        }
        | fields
    )


LIB = _instance("lib")
KEYGEN = _instance("lib-x-keygen", "lib", ComponentRole.KEYGEN)
ENCAPS = _instance("lib-x-encaps", "lib", ComponentRole.ENCAPS)
NTT = _instance("lib-x-ntt", "lib", None)  # an instance-specific part: no role
OTHER = _instance("other")
OTHER_KEYGEN = _instance("other-x-keygen", "other", ComponentRole.KEYGEN)
INSTANCES = {i.id: i for i in (LIB, KEYGEN, ENCAPS, NTT, OTHER, OTHER_KEYGEN)}

AGENT, MODEL = "react", "vendor/model-x"


def _tallies(**by_instance: tuple[int, int]) -> dict[tuple[str, str, str], tuple[int, int]]:
    return {(AGENT, MODEL, name.replace("_x_", "-x-")): t for name, t in by_instance.items()}


def test_instance_track_and_columns() -> None:
    assert instance_track(INSTANCES, "lib") == "whole"
    assert instance_track(INSTANCES, "lib-x-keygen") == "component"
    assert instance_track(INSTANCES, "unknown") == "whole"
    assert track_columns(INSTANCES, "lib-x-keygen") == {
        "track": "component",
        "parent_id": "lib",
        "component": "keygen",
        "component_role": "keygen",
    }
    assert track_columns(INSTANCES, "lib") == {
        "track": "whole",
        "parent_id": "",
        "component": "",
        "component_role": "",
    }
    assert track_columns(INSTANCES, "lib-x-ntt")["component_role"] == ""
    assert has_components(INSTANCES, ["lib", "lib-x-keygen"])
    assert not has_components(INSTANCES, ["lib", "other"])


def test_compositional_rows_flag_an_integration_gap() -> None:
    tallies = _tallies(lib=(1, 0), lib_x_keygen=(1, 1), lib_x_encaps=(1, 1))
    (row,) = compositional_rows(
        [AGENT], [MODEL], ["lib", "lib-x-keygen", "lib-x-encaps"], tallies, INSTANCES
    )

    assert (row.whole_results, row.whole_passed) == (1, 0)
    assert (row.components, row.component_results, row.component_passed) == (2, 2, 2)
    assert row.all_components_passed is True
    assert row.integration_gap is True


def test_compositional_rows_no_gap_when_the_whole_passes_or_a_component_fails() -> None:
    ids = ["lib", "lib-x-keygen", "lib-x-encaps"]

    both_pass = _tallies(lib=(1, 1), lib_x_keygen=(1, 1), lib_x_encaps=(1, 1))
    (row,) = compositional_rows([AGENT], [MODEL], ids, both_pass, INSTANCES)
    assert (row.all_components_passed, row.integration_gap) == (True, False)

    one_fails = _tallies(lib=(1, 0), lib_x_keygen=(1, 1), lib_x_encaps=(1, 0))
    (row,) = compositional_rows([AGENT], [MODEL], ids, one_fails, INSTANCES)
    assert (row.all_components_passed, row.integration_gap) == (False, False)


def test_compositional_rows_leave_unknowns_unknown() -> None:
    ids = ["lib", "lib-x-keygen"]
    (no_whole,) = compositional_rows(
        [AGENT], [MODEL], ["lib-x-keygen"], _tallies(lib_x_keygen=(1, 1)), INSTANCES
    )
    assert (no_whole.whole_results, no_whole.all_components_passed, no_whole.integration_gap) == (
        0,
        True,
        None,
    )
    (no_components,) = compositional_rows([AGENT], [MODEL], ids, _tallies(lib=(1, 0)), INSTANCES)
    assert (no_components.all_components_passed, no_components.integration_gap) == (None, None)
    assert no_components.components == 0


def test_compositional_rows_skip_parents_without_variants_and_use_every_agent_and_model() -> None:
    rows = compositional_rows(
        ["react", "other-agent"], ["m1", "m2"], ["lib", "other", "lib-x-keygen"], {}, INSTANCES
    )
    assert {r.parent_id for r in rows} == {"lib"}
    assert len(rows) == 4


def test_profile_rows_put_the_whole_result_beside_each_components() -> None:
    tallies = _tallies(lib=(2, 1), lib_x_keygen=(2, 2), lib_x_ntt=(2, 0))
    rows = profile_rows(
        [AGENT], [MODEL], ["lib", "lib-x-keygen", "lib-x-ntt", "other"], tallies, INSTANCES
    )

    assert [
        (r.unit, r.component, r.component_role, r.results, r.passed, r.pass_rate) for r in rows
    ] == [
        ("whole", "", "", 2, 1, 0.5),
        ("component", "keygen", "keygen", 2, 2, 1.0),
        ("component", "ntt", "", 2, 0, 0.0),
    ]
    assert {r.parent_id for r in rows} == {"lib"}  # "other" has no variant in this campaign


def test_profile_rows_for_a_variants_only_campaign_have_no_whole_row() -> None:
    rows = profile_rows(
        [AGENT], [MODEL], ["lib-x-keygen"], _tallies(lib_x_keygen=(1, 1)), INSTANCES
    )
    assert [r.unit for r in rows] == ["component"]
    assert rows[0].pass_rate == 1.0


def test_profile_rows_report_missing_results_as_none() -> None:
    (row,) = profile_rows([AGENT], [MODEL], ["lib-x-keygen"], {}, INSTANCES)
    assert (row.results, row.passed, row.pass_rate) == (0, 0, None)


def test_role_rows_pool_a_role_across_parents_and_skip_roleless_components() -> None:
    tallies = _tallies(
        lib_x_keygen=(2, 1), other_x_keygen=(2, 2), lib_x_encaps=(1, 0), lib_x_ntt=(3, 3)
    )
    ids = ["lib-x-keygen", "other-x-keygen", "lib-x-encaps", "lib-x-ntt"]

    rows = role_rows([AGENT], [MODEL], ids, tallies, INSTANCES)

    assert [
        (r.component_role, r.components, r.parents, r.results, r.passed, r.pass_rate) for r in rows
    ] == [
        ("keygen", 2, 2, 4, 3, 0.75),
        ("encaps", 1, 1, 1, 0, 0.0),
    ]


def _campaign(instances: list[str]) -> Campaign:
    return Campaign.model_validate(
        {
            "instances": instances,
            "agents": [AGENT],
            "models": [MODEL],
            "trials": 1,
            "settings": SETTINGS,
        }
    )


def _write_run(root: Path, samples: list[dict]) -> None:
    runs = root / "camp" / "runs"
    runs.mkdir(parents=True, exist_ok=True)
    (runs / "run-1.json").write_text(
        json.dumps(
            {
                "metadata": {"settings": SETTINGS},
                "models": [{"agent": AGENT, "model": f"openrouter/{MODEL}", "samples": samples}],
            }
        )
    )


def _sample(instance: str, score: str = "C") -> dict:
    return {
        "instance_id": instance,
        "score": score,
        "termination_reason": "completed",
        "total_cost_usd": 0.5,
    }


def test_summary_never_pools_the_two_tracks(tmp_path: Path) -> None:
    _write_run(
        tmp_path,
        [_sample("lib", "I"), _sample("lib-x-keygen"), _sample("lib-x-encaps")],
    )
    campaign = _campaign(["lib", "lib-x-keygen", "lib-x-encaps"])

    whole, component = summarize_campaign(
        campaign, load_results("camp", tmp_path), load_exclusions("camp", tmp_path), INSTANCES
    )

    assert (whole.track, whole.cells, whole.results, whole.passed, whole.pass_rate) == (
        "whole",
        1,
        1,
        0,
        0.0,
    )
    assert (component.track, component.cells, component.results, component.passed) == (
        "component",
        2,
        2,
        2,
    )
    assert component.pass_rate == 1.0 and component.total_cost_usd == 1.0


def test_summary_without_instances_is_the_old_single_whole_track(tmp_path: Path) -> None:
    _write_run(tmp_path, [_sample("lib"), _sample("lib-x-keygen")])
    campaign = _campaign(["lib", "lib-x-keygen"])

    (only,) = summarize_campaign(
        campaign, load_results("camp", tmp_path), load_exclusions("camp", tmp_path)
    )
    assert (only.track, only.results) == ("whole", 2)


def test_summary_has_no_row_for_a_track_the_campaign_lacks(tmp_path: Path) -> None:
    _write_run(tmp_path, [_sample("lib-x-keygen")])
    rows = summarize_campaign(
        _campaign(["lib-x-keygen"]),
        load_results("camp", tmp_path),
        load_exclusions("camp", tmp_path),
        INSTANCES,
    )
    assert [r.track for r in rows] == ["component"]


def _analysis(tmp_path: Path, instance_ids: list[str], samples: list[dict]) -> dict[str, Path]:
    _write_run(tmp_path, samples)
    add_exclusion("camp", Exclusion(instance="lib-x-ntt", reason="bad hole"), tmp_path)
    paths = write_analysis(
        "camp",
        _campaign(instance_ids),
        load_results("camp", tmp_path),
        load_exclusions("camp", tmp_path),
        [{"instance_id": "lib", "gold_files": 3}],
        instances=INSTANCES,
        root=tmp_path,
    )
    return {path.name: path for path in paths}


def _read(path: Path) -> list[dict[str, str]]:
    with path.open() as handle:
        return list(csv.DictReader(handle))


def test_write_analysis_adds_track_columns_and_the_component_views(tmp_path: Path) -> None:
    ids = ["lib", "lib-x-keygen", "lib-x-encaps", "lib-x-ntt"]
    files = _analysis(
        tmp_path,
        ids,
        [
            _sample("lib", "I"),
            _sample("lib-x-keygen"),
            _sample("lib-x-encaps"),
            _sample("lib-x-ntt"),
        ],
    )

    assert {"profile.csv", "compositional.csv", "by_role.csv"} <= set(files)
    results = {row["instance_id"]: row for row in _read(files["results.csv"])}
    assert set(results) == {"lib", "lib-x-keygen", "lib-x-encaps"}  # ntt was excluded
    assert results["lib-x-keygen"]["track"] == "component"
    assert results["lib-x-keygen"]["parent_id"] == "lib"
    assert results["lib-x-keygen"]["component_role"] == "keygen"
    assert results["lib"]["track"] == "whole" and results["lib"]["parent_id"] == ""
    (excluded,) = _read(files["excluded.csv"])
    assert (excluded["instance_id"], excluded["track"], excluded["excluded_reason"]) == (
        "lib-x-ntt",
        "component",
        "bad hole",
    )
    assert [row["track"] for row in _read(files["summary.csv"])] == ["whole", "component"]

    (gap,) = _read(files["compositional.csv"])
    assert gap["parent_id"] == "lib"
    assert (gap["all_components_passed"], gap["integration_gap"]) == ("True", "True")
    roles = {row["component_role"]: row for row in _read(files["by_role.csv"])}
    assert set(roles) == {"keygen", "encaps"}
    assert roles["keygen"]["pass_rate"] == "1.0"
    profile = _read(files["profile.csv"])
    assert [(r["unit"], r["instance_id"]) for r in profile] == [
        ("whole", "lib"),
        ("component", "lib-x-keygen"),
        ("component", "lib-x-encaps"),
        ("component", "lib-x-ntt"),
    ]


def test_write_analysis_writes_no_component_views_for_a_whole_migration_campaign(
    tmp_path: Path,
) -> None:
    _write_run(tmp_path, [_sample("lib"), _sample("other")])
    paths = write_analysis(
        "camp",
        _campaign(["lib", "other"]),
        load_results("camp", tmp_path),
        load_exclusions("camp", tmp_path),
        [],
        instances=INSTANCES,
        root=tmp_path,
    )
    assert {p.name for p in paths} == {
        "results.json",
        "results.csv",
        "excluded.csv",
        "summary.csv",
        "instances.csv",
        "component_failures.csv",
    }
    rows = _read(tmp_path / "camp" / "analysis" / "results.csv")
    assert {r["track"] for r in rows} == {"whole"}
