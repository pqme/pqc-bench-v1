"""Paper figures and tables for one campaign, from its committed analysis files.

    python scripts/plot_campaign.py aaai-agenticse

Reads `campaigns/<name>/analysis/` (`pqcbench campaign analyze` output) and each task's
`bench/instances/<id>/instance.json`, and writes `campaigns/<name>/analysis/figures/`
(vector PDFs for the paper, fonts embedded, and PNG previews) and `analysis/tables/` (each paper
table as a CSV and as a booktabs `.tex` for Overleaf, from the same rows, already rounded).

Sized for AAAI's two-column layout (3.3 in column, 7.0 in text width), Times-like serif at
8 pt, Okabe-Ito colors (distinguishable with the common color-vision deficiencies), and a
second cue (hatching, letters or position) wherever color carries meaning, so the figures
also read in grayscale. One trial per task and model: every count is descriptive.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.patches import Patch

REPO = Path(__file__).resolve().parents[1]
COLUMN = 3.3  # in
TEXT = 7.0  # in

# Okabe & Ito (2008), "Color Universal Design".
OKABE_ITO = {
    "orange": "#E69F00",
    "sky": "#56B4E9",
    "green": "#009E73",
    "yellow": "#F0E442",
    "blue": "#0072B2",
    "vermillion": "#D55E00",
    "purple": "#CC79A7",
    "grey": "#999999",
    "black": "#000000",
}
MODEL_LABELS = {"z-ai/glm-5.3-flash": "GLM-5.3-Flash", "openai/gpt-6.2-sol": "GPT-6.2-Sol"}
MODEL_COLORS = {"GLM-5.3-Flash": OKABE_ITO["blue"], "GPT-6.2-Sol": OKABE_ITO["orange"]}
# Outcome categories, in the order a stacked bar reads best: solved, then how far it got.
OUTCOMES = {
    "resolved": ("Resolved", OKABE_ITO["green"], "", "R"),
    "tests_failed": ("Tests failed", OKABE_ITO["vermillion"], "///", "F"),
    "tests_missing": ("Tests missing", OKABE_ITO["yellow"], "...", "M"),
    "tests_not_run": ("Tests not run", OKABE_ITO["sky"], "xx", "N"),
    "build_failed": ("Build failed", OKABE_ITO["purple"], "\\\\\\", "B"),
}
F2P_PARTS = {
    "passed": ("Passed", OKABE_ITO["green"], ""),
    "failed": ("Failed", OKABE_ITO["vermillion"], "///"),
    "absent": ("Not reported (incl. build failures)", OKABE_ITO["grey"], "..."),
}
# How a result's failing tests bear on one component: a component-specific test fails only
# when that component is stubbed out; a shared test fails when any of several are.
COMPONENT_STATUS = {
    "isolating": ("Component-specific test failed", OKABE_ITO["vermillion"], "///"),
    "shared": ("Only shared tests failed", OKABE_ITO["yellow"], "..."),
    "clear": ("No test of it failed", OKABE_ITO["sky"], ""),
}
# The agent's own attempts in its sandbox (`agent_attempts.csv`), by outcome.
BUILD_OUTCOMES = {
    "passed": ("Succeeded", OKABE_ITO["green"], ""),
    "compile_error": ("Did not compile", OKABE_ITO["vermillion"], "///"),
    "build_failed": ("Failed (other error)", OKABE_ITO["purple"], "\\\\\\"),
    "timed_out": ("Timed out", OKABE_ITO["black"], ""),
    "unknown": ("Outcome not read", OKABE_ITO["grey"], "..."),
}
TEST_OUTCOMES = {
    "passed": ("All visible tests passed", OKABE_ITO["green"], ""),
    "tests_failed": ("Some tests failed", OKABE_ITO["orange"], "///"),
    "compile_error": ("Did not compile", OKABE_ITO["vermillion"], "xx"),
    "build_failed": ("Failed (other error)", OKABE_ITO["purple"], "\\\\\\"),
    "timed_out": ("Timed out", OKABE_ITO["black"], ""),
    "unknown": ("Outcome not read", OKABE_ITO["grey"], "..."),
}
STEP_KINDS = {
    "explore": ("Explore", OKABE_ITO["sky"], ""),
    "edit": ("Edit", OKABE_ITO["orange"], "///"),
    "build": ("Build", OKABE_ITO["purple"], "\\\\\\"),
    "test": ("Test", OKABE_ITO["green"], "xx"),
    "git": ("Git", OKABE_ITO["grey"], "..."),
    "other": ("Other", OKABE_ITO["yellow"], "--"),
}


def style() -> None:
    sns.set_theme(context="paper", style="ticks", palette="colorblind")
    mpl.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Nimbus Roman", "Liberation Serif", "DejaVu Serif"],
            "font.size": 8,
            "axes.titlesize": 8,
            "axes.labelsize": 8,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "legend.fontsize": 7,
            "legend.frameon": False,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.6,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "hatch.linewidth": 0.5,
            "pdf.fonttype": 42,  # embed TrueType: what camera-ready checks ask for
            "ps.fonttype": 42,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.02,
            "figure.dpi": 150,
        }
    )


def short_name(task: str) -> str:
    """`orion-rs-orion-4d076b86` -> `orion-4d07`: the repository name and the commit."""
    parts = task.split("-")
    sha = parts[-1][:4] if len(parts[-1]) == 8 else ""
    name = parts[-2] if sha else parts[-1]
    known = {
        "password": "kage",
        "store": "kage",
        "sshd": "mina-sshd",
        "js": "ngchain",
        "core": "xray",
        "crypto": "x/crypto",
        "net": "ssh.net",
        "cryptography": "pyca",
    }
    name = known.get(name, name)
    return f"{name}-{sha}" if sha else name


def load(campaign: str) -> dict[str, pd.DataFrame]:
    analysis = REPO / "campaigns" / campaign / "analysis"
    results = pd.read_csv(analysis / "results.csv")
    results["model"] = results["model"].str.removeprefix("openrouter/").map(MODEL_LABELS)
    results["outcome"] = results["rejection_reason"].fillna("resolved")
    results.loc[results["score"] == "C", "outcome"] = "resolved"
    for col in ("fail_to_pass", "pass_to_pass"):
        split = results[col].str.split("/", expand=True).astype(int)
        results[f"{col}_passed"], results[f"{col}_total"] = split[0], split[1]
    meta = {}
    for task in results["instance_id"].unique():
        data = json.loads((REPO / "bench" / "instances" / task / "instance.json").read_text())
        meta[task] = {
            "language": "/".join(data["languages"]),
            "algorithm": "+".join(data.get("crypto_change", {}).get("after", [])) or "?",
        }
    results["language"] = results["instance_id"].map(lambda t: meta[t]["language"])
    results["algorithm"] = results["instance_id"].map(lambda t: meta[t]["algorithm"])
    results["task"] = results["instance_id"].map(short_name)
    trajectories = pd.read_csv(analysis / "trajectories.csv")
    trajectories["model"] = trajectories["model"].map(MODEL_LABELS)
    components = pd.read_csv(analysis / "component_summary.csv")
    components["model"] = components["model"].map(MODEL_LABELS)
    components["status"] = np.where(
        components["implicated"],
        "isolating",
        np.where(components["shared_failed"] > 0, "shared", "clear"),
    )
    components["role"] = components["role"].fillna("(no shared role)")
    attempts = pd.read_csv(analysis / "agent_attempts.csv")
    component_failures = pd.read_csv(analysis / "component_failures.csv")
    attempts["model"] = attempts["model"].map(MODEL_LABELS)
    return {
        "results": results,
        "trajectories": trajectories,
        "components": components,
        "attempts": attempts,
        "component_failures": component_failures,
    }


# A label printed over hatching gets a white backing so it stays legible.
LABEL_BOX = {"facecolor": "white", "edgecolor": "none", "pad": 0.8, "alpha": 0.9}


def save(fig: plt.Figure, out: Path, name: str) -> None:
    fig.savefig(out / f"{name}.pdf")
    fig.savefig(out / f"{name}.png", dpi=300)
    plt.close(fig)


def _legend(ax: plt.Axes, entries: dict, ncol: int, **kwargs) -> None:
    handles = [
        Patch(facecolor=color, edgecolor="black", linewidth=0.4, hatch=hatch, label=label)
        for label, color, hatch, *_ in entries.values()
    ]
    ax.legend(handles=handles, ncol=ncol, handlelength=1.4, columnspacing=0.9, **kwargs)


def fig_outcomes(r: pd.DataFrame, out: Path) -> None:
    """How each model's 29 tasks ended, as one stacked bar per model."""
    counts = r.groupby(["model", "outcome"]).size().unstack(fill_value=0)
    models = list(MODEL_COLORS)
    fig, ax = plt.subplots(figsize=(COLUMN, 1.25))
    for y, model in enumerate(models):
        left = 0
        for key, (_, color, hatch, _) in OUTCOMES.items():
            n = int(counts.loc[model].get(key, 0)) if model in counts.index else 0
            if not n:
                continue
            ax.barh(y, n, left=left, color=color, hatch=hatch, edgecolor="black", linewidth=0.4)
            ax.text(left + n / 2, y, str(n), ha="center", va="center", fontsize=7, bbox=LABEL_BOX)
            left += n
    ax.set_yticks(range(len(models)), models)
    ax.invert_yaxis()
    ax.set_xlim(0, len(r) // len(models))
    ax.set_xlabel("Tasks")
    _legend(ax, OUTCOMES, ncol=3, loc="lower center", bbox_to_anchor=(0.45, 1.0))
    save(fig, out, "outcomes")


def fig_paired(r: pd.DataFrame, out: Path) -> None:
    """Every task's outcome under both models, grouped by agreement."""
    wide = r.pivot(index="task", columns="model", values="outcome")
    a, b = list(MODEL_COLORS)
    resolved = wide == "resolved"
    group = np.select(
        [resolved[a] & resolved[b], resolved[b] & ~resolved[a], resolved[a] & ~resolved[b]],
        [0, 1, 2],
        3,
    )
    names = ["Both", f"{b}\nonly", f"{a}\nonly", "Neither"]
    wide = wide.assign(group=group).sort_values(["group", "task"])
    codes = {k: i for i, k in enumerate(OUTCOMES)}
    matrix = np.array([[codes[wide.loc[t, m]] for t in wide.index] for m in (a, b)])
    cmap = mpl.colors.ListedColormap([c for _, c, _, _ in OUTCOMES.values()])
    fig, ax = plt.subplots(figsize=(TEXT, 1.35))
    ax.imshow(matrix, cmap=cmap, vmin=-0.5, vmax=len(OUTCOMES) - 0.5, aspect="auto")
    for (i, j), code in np.ndenumerate(matrix):
        letter = list(OUTCOMES.values())[code][3]
        ax.text(j, i, letter, ha="center", va="center", fontsize=6.5)
    ax.set_yticks([0, 1], [a, b])
    ax.set_xticks(range(len(wide)), wide.index, rotation=60, ha="right", fontsize=6)
    ax.set_xticks(np.arange(-0.5, len(wide)), minor=True)
    ax.set_yticks([-0.5, 0.5, 1.5], minor=True)
    ax.grid(which="minor", color="white", linewidth=1.2)
    ax.tick_params(which="minor", length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    bounds = np.flatnonzero(np.diff(wide["group"].to_numpy())) + 0.5
    for x in bounds:
        ax.axvline(x, color="black", linewidth=1.0)
    starts = np.concatenate([[-0.5], bounds, [len(wide) - 0.5]])
    for g, (lo, hi) in enumerate(zip(starts[:-1], starts[1:])):
        n = int((wide["group"] == g).sum())
        if n:
            ax.text(
                (lo + hi) / 2,
                -0.75,
                (f"{names[g]} ({n})"),
                ha="center",
                va="bottom",
                fontsize=7,
            )
    handles = [
        Patch(facecolor=c, edgecolor="black", linewidth=0.4, label=f"{letter} {label}")
        for label, c, _, letter in OUTCOMES.values()
    ]
    ax.legend(handles=handles, ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.62))
    save(fig, out, "paired_tasks")


def fig_f2p(r: pd.DataFrame, out: Path) -> None:
    """How far each task got: the share of its fail-to-pass tests that passed, failed or
    never reported, per model."""
    r = r.copy()
    r["passed"] = r["fail_to_pass_passed"] / r["fail_to_pass_total"]
    r["failed"] = r["fail_to_pass_failed"].fillna(0) / r["fail_to_pass_total"]
    # Rejected before any test ran (no failed/absent split): count the rest as absent.
    r["absent"] = 1 - r["passed"] - r["failed"]
    order = (
        r.groupby("task")["passed"].mean().sort_values(ascending=True).index.tolist()
    )  # best at the top
    fig, axes = plt.subplots(1, 2, figsize=(TEXT, 4.3), sharey=True)
    for ax, model in zip(axes, MODEL_COLORS):
        sub = r[r["model"] == model].set_index("task").loc[order]
        left = np.zeros(len(sub))
        for key, (_, color, hatch) in F2P_PARTS.items():
            ax.barh(
                range(len(sub)),
                sub[key],
                left=left,
                color=color,
                hatch=hatch,
                edgecolor="black",
                linewidth=0.3,
                height=0.75,
            )
            left += sub[key].to_numpy()
        for y, (task, row) in enumerate(sub.iterrows()):
            ax.text(
                1.01,
                y,
                f"{row['fail_to_pass_passed']}/{row['fail_to_pass_total']}",
                va="center",
                fontsize=5.5,
            )
        ax.set_title(model)
        ax.set_xlim(0, 1)
        ax.xaxis.set_major_formatter(mpl.ticker.PercentFormatter(1.0))
        ax.set_xlabel("Share of fail-to-pass tests")
    axes[0].set_yticks(range(len(order)), order, fontsize=6)
    _legend(axes[0], F2P_PARTS, ncol=3, loc="lower left", bbox_to_anchor=(0.3, 1.04))
    fig.subplots_adjust(wspace=0.18)
    save(fig, out, "f2p_breakdown")


def fig_component_roles(c: pd.DataFrame, out: Path) -> None:
    """Per component role: how often a test covering it failed in each model's results."""
    counts = c.groupby(["role", "model", "status"]).size().unstack(fill_value=0)
    roles = c.groupby("role").size().sort_values(ascending=False).index.tolist()
    models = list(MODEL_COLORS)
    fig, ax = plt.subplots(figsize=(TEXT, 2.2))
    width = 0.38
    x = np.arange(len(roles))
    for k, model in enumerate(models):
        bottom = np.zeros(len(roles))
        for status, (_, color, hatch) in COMPONENT_STATUS.items():
            vals = np.array(
                [
                    counts.loc[(role, model)].get(status, 0) if (role, model) in counts.index else 0
                    for role in roles
                ]
            )
            ax.bar(
                x + (k - 0.5) * width,
                vals,
                width,
                bottom=bottom,
                color=color,
                hatch=hatch,
                edgecolor="black",
                linewidth=0.3,
            )
            bottom += vals
        for xi, total in zip(x, bottom):
            ax.text(
                xi + (k - 0.5) * width,
                total + 0.3,
                "G" if k == 0 else "S",
                ha="center",
                va="bottom",
                fontsize=5.5,
                color=MODEL_COLORS[model],
                fontweight="bold",
            )
    ax.set_xticks(x, roles, rotation=30, ha="right")
    ax.set_ylabel("Results with a component in this role")
    _legend(ax, COMPONENT_STATUS, ncol=3, loc="upper right")
    ax.text(
        0.0,
        1.02,
        "Left bar (G): GLM-5.3-Flash; right bar (S): GPT-6.2-Sol",
        transform=ax.transAxes,
        fontsize=6.5,
    )
    save(fig, out, "component_roles")


def fig_component_matrix(c: pd.DataFrame, out: Path) -> None:
    """Each parent task's roles under each model, coloured by which of its tests failed
    (worst status when a role has several components)."""
    rank = {"clear": 0, "shared": 1, "isolating": 2}
    c = c.assign(rank=c["status"].map(rank), task=c["instance_id"].map(short_name))
    worst = c.groupby(["model", "task", "role"])["rank"].max().unstack()
    roles = c.groupby("role").size().sort_values(ascending=False).index.tolist()
    tasks = sorted(c["task"].unique())
    roles_of = c.groupby("task")["role"].agg(set)
    # -1: the parent has the component, but this result has no diagnosis (its build failed
    # or its tests never ran), so nothing is known about it.
    no_result = "#DDDDDD"
    cmap = mpl.colors.ListedColormap(
        [no_result, *[color for _, color, _ in COMPONENT_STATUS.values()][::-1]]
    )
    fig, axes = plt.subplots(1, 2, figsize=(TEXT, 3.0), sharey=True)
    marks = {-1: "–", 0: "", 1: "S", 2: "C"}
    for ax, model in zip(axes, MODEL_COLORS):
        grid = worst.loc[model].reindex(index=tasks, columns=roles)
        for task in tasks:
            if grid.loc[task].isna().all():
                for role in roles_of[task]:
                    grid.loc[task, role] = -1
        ax.imshow(grid.to_numpy(dtype=float), cmap=cmap, vmin=-1.5, vmax=2.5, aspect="auto")
        for (i, j), v in np.ndenumerate(grid.to_numpy(dtype=float)):
            if not np.isnan(v):
                ax.text(j, i, marks[int(v)], ha="center", va="center", fontsize=5.5)
        ax.set_xticks(range(len(roles)), roles, rotation=60, ha="right", fontsize=6)
        ax.set_xticks(np.arange(-0.5, len(roles)), minor=True)
        ax.set_yticks(np.arange(-0.5, len(tasks)), minor=True)
        ax.grid(which="minor", color="white", linewidth=0.8)
        ax.tick_params(which="minor", length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_title(model)
    axes[0].set_yticks(range(len(tasks)), tasks, fontsize=6)
    handles = [
        Patch(facecolor=color, edgecolor="black", linewidth=0.4, label=f"{mark} {label}".strip())
        for (label, color, _), mark in zip(COMPONENT_STATUS.values(), ["C", "S", ""])
    ]
    handles.append(
        Patch(
            facecolor=no_result,
            edgecolor="black",
            linewidth=0.4,
            label="– No test result (build failed or tests not run)",
        )
    )
    handles.append(
        Patch(facecolor="white", edgecolor="black", linewidth=0.4, label="No such component")
    )
    axes[1].legend(handles=handles, loc="upper left", bbox_to_anchor=(1.02, 1.0))
    save(fig, out, "component_matrix")


def fig_trajectory_mix(t: pd.DataFrame, out: Path) -> None:
    """What the agents spent their tool calls on, by model and outcome."""
    groups = []
    for model in MODEL_COLORS:
        for resolved in (True, False):
            sub = t[(t["model"] == model) & (t["resolved"] == resolved)]
            total = sub["tool_calls"].sum() or 1
            shares = {k: sub[f"{k}_steps"].sum() / total for k in STEP_KINDS}
            label = f"{model}\n{'resolved' if resolved else 'unresolved'} (n={len(sub)})"
            groups.append((label, shares))
    fig, ax = plt.subplots(figsize=(COLUMN, 1.9))
    for y, (_, shares) in enumerate(groups):
        left = 0.0
        for key, (_, color, hatch) in STEP_KINDS.items():
            ax.barh(
                y,
                shares[key],
                left=left,
                color=color,
                hatch=hatch,
                edgecolor="black",
                linewidth=0.3,
            )
            if shares[key] >= 0.08:
                ax.text(
                    left + shares[key] / 2,
                    y,
                    f"{shares[key]:.0%}",
                    ha="center",
                    va="center",
                    fontsize=6,
                    bbox=LABEL_BOX,
                )
            left += shares[key]
    ax.set_yticks(range(len(groups)), [g[0] for g in groups], fontsize=6.5)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(mpl.ticker.PercentFormatter(1.0))
    ax.set_xlabel("Share of tool calls")
    _legend(ax, STEP_KINDS, ncol=3, loc="lower center", bbox_to_anchor=(0.35, 1.0))
    save(fig, out, "trajectory_mix")


def _plain_count(value: float, _pos: int) -> str:
    """A log-axis tick as a plain number (`300`, not `3 x 10^2`)."""
    return f"{value:,.0f}" if value >= 1 else f"{value:g}"


def _plain_usd(value: float, _pos: int) -> str:
    """A log-axis tick as a dollar amount (`$0.03`, `$1`)."""
    return f"${value:,.0f}" if value >= 1 else f"${value:.2g}"


def _agreement_groups(r: pd.DataFrame) -> pd.DataFrame:
    """One row per task: each model's outcome and resolved flag, and which group of the
    paired comparison it falls in (0 both resolved, 1 only the second model, 2 only the
    first, 3 neither), with the group's display name."""
    a, b = list(MODEL_COLORS)
    wide = r.pivot(index="task", columns="model", values="outcome")
    resolved = wide == "resolved"
    group = np.select(
        [resolved[a] & resolved[b], resolved[b] & ~resolved[a], resolved[a] & ~resolved[b]],
        [0, 1, 2],
        3,
    )
    names = ["Both resolved", f"Only {b}", f"Only {a}", "Neither"]
    return wide.assign(group=group, group_name=[names[g] for g in group])


def fig_effort(t: pd.DataFrame, r: pd.DataFrame, out: Path) -> None:
    """Tool calls and cost per task, the two models side by side on each task, tasks grouped
    by which model resolved them. A filled circle is a resolved task, a cross an unresolved
    one; the grey line joins the two models' values on the same task."""
    groups = _agreement_groups(r)
    t = t.assign(task=t["instance_id"].map(short_name))
    calls = t.pivot(index="task", columns="model", values="tool_calls")
    cost = t.pivot(index="task", columns="model", values="total_cost_usd")
    a, b = list(MODEL_COLORS)
    order = (
        groups.assign(calls=calls[a])
        .sort_values(["group", "calls"], ascending=[True, False])
        .index.tolist()
    )
    y = {task: k for k, task in enumerate(order)}
    fig, axes = plt.subplots(1, 2, figsize=(TEXT, 4.9), sharey=True)
    for ax, values, fmt, label in (
        (axes[0], calls, _plain_count, "Tool calls (log scale)"),
        (axes[1], cost, _plain_usd, "Cost in USD (log scale)"),
    ):
        for task in order:
            ax.plot(
                [values.loc[task, a], values.loc[task, b]],
                [y[task]] * 2,
                color=OKABE_ITO["grey"],
                linewidth=0.7,
                zorder=1,
            )
        for model in (a, b):
            for task in order:
                done = groups.loc[task, model] == "resolved"
                ax.scatter(
                    values.loc[task, model],
                    y[task],
                    s=18 if done else 22,
                    marker="o" if done else "X",
                    color=MODEL_COLORS[model],
                    edgecolor="black",
                    linewidth=0.3,
                    zorder=3,
                )
        ax.set_xscale("log")
        ax.xaxis.set_major_locator(mpl.ticker.LogLocator(base=10, subs=(1, 3)))
        ax.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())
        ax.xaxis.set_major_formatter(mpl.ticker.FuncFormatter(fmt))
        ax.set_xlabel(label)
        ax.grid(axis="x", color="#E5E5E5", linewidth=0.5, zorder=0)
        bounds = np.flatnonzero(np.diff(groups.loc[order, "group"].to_numpy())) + 0.5
        for boundary in bounds:
            ax.axhline(boundary, color="black", linewidth=0.6)
    axes[0].set_yticks(range(len(order)), order, fontsize=6)
    axes[0].set_ylim(len(order) - 0.5, -0.5)
    names = groups.loc[order, "group_name"].tolist()
    for name in dict.fromkeys(names):
        rows = [k for k, n in enumerate(names) if n == name]
        axes[1].text(
            1.02,
            (min(rows) + max(rows)) / 2,
            f"{name} ({len(rows)})",
            transform=mpl.transforms.blended_transform_factory(
                axes[1].transAxes, axes[1].transData
            ),
            va="center",
            fontsize=7,
        )
    handles = [
        mpl.lines.Line2D(
            [],
            [],
            marker=marker,
            linestyle="",
            markerfacecolor=MODEL_COLORS[model],
            markeredgecolor="black",
            markeredgewidth=0.3,
            markersize=4.5,
            label=f"{model}, {state}",
        )
        for model in (a, b)
        for marker, state in (("o", "resolved"), ("X", "unresolved"))
    ]
    axes[0].legend(handles=handles, ncol=4, loc="lower left", bbox_to_anchor=(0, 1.0))
    fig.subplots_adjust(wspace=0.06)
    save(fig, out, "effort")


FAILURE_KINDS = {k: v for k, v in OUTCOMES.items() if k != "resolved"}


def failure_rows(
    r: pd.DataFrame, a: pd.DataFrame, t: pd.DataFrame, cf: pd.DataFrame
) -> pd.DataFrame:
    """One row per unresolved (task, model): how it was graded, how many fail-to-pass tests
    failed or never reported, the components those tests cover, the failing tests, and the
    agent's own failed builds and test runs before submitting."""
    status = _last_test_status(a, t).set_index(["instance_id", "model"])["status"]
    attempts = a.assign(
        failed_build=(a["kind"] == "build") & a["outcome"].isin(FAILED_BUILD),
        failed_test=(a["kind"] == "test") & a["outcome"].isin(FAILED_TEST),
    )
    own = attempts.groupby(["instance_id", "model"])[["failed_build", "failed_test"]].sum()
    cf = cf.assign(model=cf["model"].str.removeprefix("openrouter/").map(MODEL_LABELS))
    rows = []
    for _, row in r[r["outcome"] != "resolved"].iterrows():
        key = (row["instance_id"], row["model"])
        failing = cf[(cf["instance_id"] == key[0]) & (cf["model"] == key[1])]
        if row["outcome"] == "tests_missing":
            # No test failed: the diagnosis rows are tests that never reported.
            failing = failing.iloc[0:0]
        tests = sorted(failing["test_id"].unique())
        covered = failing[failing["kind"].isin(["isolating", "shared"])]
        components = sorted(set(covered["component"].dropna()))
        rows.append(
            {
                "task": row["task"],
                "instance_id": key[0],
                "model": key[1],
                "outcome": OUTCOMES[row["outcome"]][0],
                "algorithm": row["algorithm"],
                "language": row["language"],
                "f2p_failed": int(row["fail_to_pass_total"] - row["fail_to_pass_passed"]),
                "f2p_total": int(row["fail_to_pass_total"]),
                "components_with_failing_tests": ", ".join(components),
                "own_failed_builds": int(own.loc[key, "failed_build"]) if key in own.index else 0,
                "own_failed_test_runs": int(own.loc[key, "failed_test"]) if key in own.index else 0,
                "last_own_test_run": LAST_TEST_STATUS[status.get(key, "no_tests")][0],
                "failing_tests": "; ".join(tests[:5])
                + (f"; ... ({len(tests)})" if len(tests) > 5 else ""),
            }
        )
    return pd.DataFrame(rows)


def fig_failures(f: pd.DataFrame, r: pd.DataFrame, out: Path) -> None:
    """Every unresolved task and model: (a) how the submission was graded, with the share of
    fail-to-pass tests that did not pass; (b) the agent's own failed builds and test runs
    before it submitted. Tasks both models failed first."""
    a, b = list(MODEL_COLORS)
    groups = _agreement_groups(r)
    tasks = groups[groups["group"] > 0].sort_values(["group", "task"], ascending=[False, True])
    order = tasks.index.tolist()
    fig, (ax_g, ax_o) = plt.subplots(
        1, 2, figsize=(TEXT, 4.4), sharey=True, gridspec_kw={"width_ratios": [1, 1.6]}
    )
    keyed = f.set_index(["task", "model"])
    codes = list(FAILURE_KINDS)
    for j, model in enumerate((a, b)):
        for i, task in enumerate(order):
            if (task, model) not in keyed.index:
                ax_g.add_patch(
                    mpl.patches.Rectangle(
                        (j - 0.45, i - 0.42),
                        0.9,
                        0.84,
                        facecolor="white",
                        edgecolor="#BBBBBB",
                        linewidth=0.4,
                    )
                )
                ax_g.text(j, i, "resolved", ha="center", va="center", fontsize=5.5, color="#777777")
                continue
            row = keyed.loc[(task, model)]
            kind = codes[[OUTCOMES[k][0] for k in codes].index(row["outcome"])]
            _, color, hatch, _ = OUTCOMES[kind]
            ax_g.add_patch(
                mpl.patches.Rectangle(
                    (j - 0.45, i - 0.42),
                    0.9,
                    0.84,
                    facecolor=color,
                    hatch=hatch,
                    edgecolor="black",
                    linewidth=0.3,
                )
            )
            ax_g.text(
                j,
                i,
                f"{row['f2p_failed']:,}/{row['f2p_total']:,} not passed",
                ha="center",
                va="center",
                fontsize=5.5,
                bbox=LABEL_BOX,
            )
    ax_g.set_xlim(-0.5, 1.5)
    ax_g.set_xticks([0, 1], [a, b])
    ax_g.xaxis.tick_top()
    ax_g.set_yticks(range(len(order)), order, fontsize=6)
    ax_g.set_ylim(len(order) - 0.5, -0.5)
    ax_g.set_title("(a) Graded result (fail-to-pass tests)", loc="left", pad=14)
    for spine in ("bottom", "right", "top"):
        ax_g.spines[spine].set_visible(False)
    ax_g.tick_params(axis="x", length=0)
    present = {k: v for k, v in FAILURE_KINDS.items() if (f["outcome"] == v[0]).any()}
    _legend(ax_g, present, ncol=2, loc="upper left", bbox_to_anchor=(-0.45, -0.01))

    height = 0.2
    for k, model in enumerate((a, b)):
        sub = f[f["model"] == model].set_index("task").reindex(order)
        for m, (col, hatch, label) in enumerate(
            (
                ("own_failed_builds", "", "failed builds"),
                ("own_failed_test_runs", "///", "failed test runs"),
            )
        ):
            offset = (k * 2 + m - 1.5) * height
            vals = sub[col].fillna(0).to_numpy()
            ax_o.barh(
                np.arange(len(order)) + offset,
                vals,
                height,
                color=MODEL_COLORS[model],
                hatch=hatch,
                edgecolor="black",
                linewidth=0.3,
                label=f"{model}: {label}",
            )
    ax_o.set_xlabel("The agent's own failed attempts before submitting")
    ax_o.set_title("(b) Own builds and test runs that failed", loc="left", pad=14)
    ax_o.legend(ncol=1, loc="lower right")
    ax_o.grid(axis="x", color="#E5E5E5", linewidth=0.5)
    both = int((tasks["group"] == 3).sum())
    for ax in (ax_g, ax_o):
        ax.axhline(both - 0.5, color="black", linewidth=0.6)
    side = mpl.transforms.blended_transform_factory(ax_o.transAxes, ax_o.transData)
    for label, lo, hi in (
        (f"Both failed ({both})", 0, both - 1),
        (f"One model failed ({len(order) - both})", both, len(order) - 1),
    ):
        ax_o.text(1.02, (lo + hi) / 2, label, transform=side, va="center", fontsize=7)
    fig.subplots_adjust(wspace=0.05)
    save(fig, out, "failures")


FAILED_BUILD = ("compile_error", "build_failed", "timed_out")
FAILED_TEST = ("tests_failed", "compile_error", "build_failed", "timed_out")

# Each task's last test run in the agent's sandbox, against how the task was graded.
LAST_TEST_STATUS = {
    "green_resolved": ("All visible tests passed; resolved", OKABE_ITO["green"], ""),
    "green_unresolved": ("All visible tests passed; not resolved", OKABE_ITO["yellow"], "..."),
    "red": ("Some visible tests still failing", OKABE_ITO["orange"], "///"),
    "no_counts": ("Ran tests, no pass/fail count read", OKABE_ITO["grey"], "xx"),
    "no_tests": ("Never ran tests", "white", ""),
}


def _stacked_counts(
    ax: plt.Axes, counts: pd.DataFrame, entries: dict, title: str, unit: str
) -> None:
    """One horizontal bar per model of `counts` (models x `entries` keys), each segment
    labelled with its count, the bar with its total; the legend, of the categories that
    occur, to the right."""
    models = list(MODEL_COLORS)
    counts = counts.reindex(index=models, columns=list(entries), fill_value=0)
    widest = counts.sum(axis=1).max() or 1
    for y, model in enumerate(models):
        left = 0
        for key, (_, color, hatch) in entries.items():
            n = int(counts.loc[model, key])
            if not n:
                continue
            ax.barh(y, n, left=left, color=color, hatch=hatch, edgecolor="black", linewidth=0.3)
            if n / widest >= 0.05:
                ax.text(
                    left + n / 2, y, str(n), ha="center", va="center", fontsize=6, bbox=LABEL_BOX
                )
            left += n
        ax.text(left + widest * 0.01, y, f"{left} {unit}", va="center", fontsize=6)
    ax.set_yticks(range(len(models)), models)
    ax.invert_yaxis()
    ax.set_xlim(0, widest * 1.18)
    ax.set_xlabel(f"Number of {unit}", labelpad=1)
    ax.set_title(title, loc="left")
    present = {k: v for k, v in entries.items() if counts[k].sum()}
    _legend(ax, present, ncol=1, loc="center left", bbox_to_anchor=(1.0, 0.5))


def _last_test_status(a: pd.DataFrame, t: pd.DataFrame) -> pd.DataFrame:
    """Per task and model, `LAST_TEST_STATUS` of the agent's last test run that reported a
    pass/fail count, with that run's `tests_passed`/`tests_failed`."""
    tests = a[a["kind"] == "test"]
    counted = tests.dropna(subset=["tests_passed", "tests_failed"])
    counted = counted[(counted["tests_passed"] + counted["tests_failed"]) > 0]
    last = counted.sort_values("attempt").groupby(["instance_id", "model"]).tail(1)
    last = last.set_index(["instance_id", "model"])
    ran = set(zip(tests["instance_id"], tests["model"]))
    rows = []
    for _, row in t.iterrows():
        key = (row["instance_id"], row["model"])
        passed = failed = np.nan
        if key in last.index:
            passed, failed = last.loc[key, "tests_passed"], last.loc[key, "tests_failed"]
            if failed:
                status = "red"
            else:
                status = "green_resolved" if row["resolved"] else "green_unresolved"
        else:
            status = "no_counts" if key in ran else "no_tests"
        rows.append(
            {
                "instance_id": key[0],
                "model": key[1],
                "status": status,
                "tests_passed": passed,
                "tests_failed": failed,
            }
        )
    return pd.DataFrame(rows)


def fig_build_test(a: pd.DataFrame, t: pd.DataFrame, out: Path) -> None:
    """The agent's own builds and test runs in its sandbox, before it submitted: how each
    attempt ended, and where each task's visible tests stood at its last test run."""
    fig, axes = plt.subplots(3, 1, figsize=(TEXT, 3.6))
    by_outcome = a.groupby(["kind", "model", "outcome"]).size()
    _stacked_counts(
        axes[0],
        by_outcome.loc["build"].unstack(fill_value=0),
        BUILD_OUTCOMES,
        "(a) Build attempts, by how they ended",
        "builds",
    )
    _stacked_counts(
        axes[1],
        by_outcome.loc["test"].unstack(fill_value=0),
        TEST_OUTCOMES,
        "(b) Test runs, by how they ended",
        "runs",
    )
    status = _last_test_status(a, t)
    _stacked_counts(
        axes[2],
        status.groupby(["model", "status"]).size().unstack(fill_value=0),
        LAST_TEST_STATUS,
        "(c) Tasks, by the agent's last test run",
        "tasks",
    )
    fig.subplots_adjust(hspace=1.25)
    save(fig, out, "build_test_attempts")


def fig_by_algorithm(r: pd.DataFrame, out: Path) -> None:
    """Resolved share by the post-quantum algorithm the task adds."""
    rows = []
    for _, row in r.iterrows():
        for algorithm in row["algorithm"].split("+"):
            rows.append(
                {
                    "model": row["model"],
                    "algorithm": algorithm,
                    "resolved": row["outcome"] == "resolved",
                }
            )
    df = pd.DataFrame(rows)
    agg = df.groupby(["algorithm", "model"])["resolved"].agg(["sum", "count"]).reset_index()
    order = df.groupby("algorithm").size().sort_values(ascending=False).index.tolist()
    fig, ax = plt.subplots(figsize=(COLUMN, 1.8))
    width = 0.38
    for k, model in enumerate(MODEL_COLORS):
        sub = agg[agg["model"] == model].set_index("algorithm").reindex(order)
        x = np.arange(len(order)) + (k - 0.5) * width
        share = sub["sum"] / sub["count"]
        ax.bar(
            x,
            share,
            width,
            color=MODEL_COLORS[model],
            hatch="" if k == 0 else "///",
            edgecolor="black",
            linewidth=0.3,
            label=model,
        )
        for xi, (s, n) in zip(x, zip(sub["sum"], sub["count"])):
            ax.text(
                xi, (s / n) + 0.02, f"{int(s)}/{int(n)}", ha="center", va="bottom", fontsize=5.5
            )
    ax.set_xticks(range(len(order)), order)
    ax.set_ylim(0, 1.12)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.yaxis.set_major_formatter(mpl.ticker.PercentFormatter(1.0))
    ax.set_ylabel("Tasks resolved")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2)
    save(fig, out, "by_algorithm")


def _latex_escape(value: object) -> str:
    text = "" if value is None or (isinstance(value, float) and np.isnan(value)) else str(value)
    for char, escaped in (
        ("\\", r"\textbackslash{}"),
        ("&", r"\&"),
        ("%", r"\%"),
        ("$", r"\$"),
        ("#", r"\#"),
        ("_", r"\_"),
        ("{", r"\{"),
        ("}", r"\}"),
    ):
        text = text.replace(char, escaped)
    return text


def _header(column: str) -> str:
    """A CSV column name as a table header: `resolved_pct` -> `Resolved (%)`."""
    text = column
    for suffix, unit in (("_pct", " (%)"), ("_usd", " ($)")):
        if text.endswith(suffix):
            text = text[: -len(suffix)] + unit
    text = text.replace("_", " ").replace("f2p", "F2P").replace("p2p", "P2P")
    return text[0].upper() + text[1:] if text else text


def write_table(df: pd.DataFrame, out: Path, name: str) -> None:
    """`name.csv` and `name.tex` (a booktabs `tabular` to paste into Overleaf; needs
    `\\usepackage{booktabs}`), from the same rows. Numeric columns are right-aligned."""
    df.to_csv(out / f"{name}.csv", index=False)
    align = "".join("r" if pd.api.types.is_numeric_dtype(df[col]) else "l" for col in df.columns)
    lines = [
        rf"\begin{{tabular}}{{{align}}}",
        r"\toprule",
        " & ".join(_latex_escape(_header(col)) for col in df.columns) + r" \\",
        r"\midrule",
    ]
    for _, row in df.iterrows():
        lines.append(" & ".join(_latex_escape(v) for v in row) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (out / f"{name}.tex").write_text("\n".join(lines) + "\n")


def _pct(numerator: float, denominator: float) -> float:
    return round(100 * numerator / denominator, 1) if denominator else float("nan")


def tables(
    r: pd.DataFrame, t: pd.DataFrame, c: pd.DataFrame, attempts: pd.DataFrame, out: Path
) -> None:
    """Paper tables as CSV, one file per table: a row per table row, a column per table
    column, already rounded, so each converts to the paper's table format as it is."""
    models = list(MODEL_COLORS)

    summary = []
    for model in models:
        sub, tsub = r[r["model"] == model], t[t["model"] == model]
        counts = sub["outcome"].value_counts()
        summary.append(
            {
                "model": model,
                "tasks": len(sub),
                "resolved": int(counts.get("resolved", 0)),
                "resolved_pct": _pct(counts.get("resolved", 0), len(sub)),
                **{key: int(counts.get(key, 0)) for key in OUTCOMES if key != "resolved"},
                "total_cost_usd": round(sub["total_cost_usd"].sum(), 2),
                "mean_cost_usd": round(sub["total_cost_usd"].mean(), 3),
                "median_tool_calls": float(tsub["tool_calls"].median()),
                "ran_own_tests_pct": _pct(tsub["ran_tests"].sum(), len(tsub)),
            }
        )
    write_table(pd.DataFrame(summary), out, "summary")

    wide = r.pivot(index="instance_id", columns="model", values="outcome") == "resolved"
    a, b = models
    write_table(
        pd.DataFrame(
            [
                {
                    f"{a} \\ {b}": f"{a} resolved",
                    f"{b} resolved": int((wide[a] & wide[b]).sum()),
                    f"{b} unresolved": int((wide[a] & ~wide[b]).sum()),
                },
                {
                    f"{a} \\ {b}": f"{a} unresolved",
                    f"{b} resolved": int((~wide[a] & wide[b]).sum()),
                    f"{b} unresolved": int((~wide[a] & ~wide[b]).sum()),
                },
            ]
        ),
        out,
        "paired",
    )

    per_task = []
    for task, group in r.groupby("instance_id"):
        first = group.iloc[0]
        row = {
            "task": first["task"],
            "instance_id": task,
            "language": first["language"],
            "algorithm": first["algorithm"],
            "fail_to_pass": int(first["fail_to_pass_total"]),
            "pass_to_pass": int(first["pass_to_pass_total"]),
        }
        for model in models:
            m = group[group["model"] == model].iloc[0]
            row[f"{model} outcome"] = OUTCOMES[m["outcome"]][0]
            row[f"{model} F2P passed"] = int(m["fail_to_pass_passed"])
            row[f"{model} F2P absent"] = (
                int(m["fail_to_pass_absent"]) if pd.notna(m["fail_to_pass_absent"]) else ""
            )
        per_task.append(row)
    write_table(pd.DataFrame(per_task).sort_values("task"), out, "tasks")

    roles = []
    for role, group in c.groupby("role"):
        row: dict[str, object] = {"role": role}
        for model in models:
            sub = group[group["model"] == model]
            row[f"{model} results"] = len(sub)
            for status, (label, _, _) in COMPONENT_STATUS.items():
                row[f"{model} {label.lower()}"] = int((sub["status"] == status).sum())
        roles.append(row)
    write_table(
        pd.DataFrame(roles).sort_values(f"{a} results", ascending=False), out, "component_roles"
    )

    trajectory = []
    for model in models:
        for resolved in (True, False):
            sub = t[(t["model"] == model) & (t["resolved"] == resolved)]
            calls = sub["tool_calls"].sum() or 1
            trajectory.append(
                {
                    "model": model,
                    "outcome": "resolved" if resolved else "unresolved",
                    "tasks": len(sub),
                    "median_tool_calls": float(sub["tool_calls"].median()),
                    **{
                        f"{label.lower()}_pct": _pct(sub[f"{key}_steps"].sum(), calls)
                        for key, (label, _, _) in STEP_KINDS.items()
                    },
                    "median_first_edit_step": float(sub["first_edit_step"].median()),
                    "ran_own_tests_pct": _pct(sub["ran_tests"].sum(), len(sub)),
                    "mean_cost_usd": round(sub["total_cost_usd"].mean(), 3),
                }
            )
    write_table(pd.DataFrame(trajectory), out, "trajectory")

    build_test = []
    status = _last_test_status(attempts, t)
    for model in models:
        sub = attempts[attempts["model"] == model]
        builds, runs = sub[sub["kind"] == "build"], sub[sub["kind"] == "test"]
        last = status[status["model"] == model]
        failed_build = builds["outcome"].isin(FAILED_BUILD)
        build_test.append(
            {
                "model": model,
                "build_attempts": len(builds),
                "builds_failed": int(failed_build.sum()),
                "builds_failed_pct": _pct(failed_build.sum(), len(builds)),
                "tasks_with_a_failed_build": builds[failed_build]["instance_id"].nunique(),
                "test_runs": len(runs),
                **{
                    f"test_runs_{key}": int((runs["outcome"] == key).sum()) for key in TEST_OUTCOMES
                },
                **{f"tasks_{key}": int((last["status"] == key).sum()) for key in LAST_TEST_STATUS},
                "visible_tests_passed_last_run": int(last["tests_passed"].sum()),
                "visible_tests_last_run": int((last["tests_passed"] + last["tests_failed"]).sum()),
            }
        )
    write_table(pd.DataFrame(build_test), out, "build_test")

    for column, name in (("algorithm", "by_algorithm"), ("language", "by_language")):
        rows = []
        exploded = r.assign(**{column: r[column].str.split("[+/]", regex=True)}).explode(column)
        for value, group in exploded.groupby(column):
            row = {column: value, "tasks": group["instance_id"].nunique()}
            for model in models:
                sub = group[group["model"] == model]
                n = int((sub["outcome"] == "resolved").sum())
                row[f"{model} resolved"] = n
                row[f"{model} resolved_pct"] = _pct(n, len(sub))
            rows.append(row)
        write_table(pd.DataFrame(rows).sort_values("tasks", ascending=False), out, name)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("campaign")
    args = parser.parse_args()
    style()
    data = load(args.campaign)
    out = REPO / "campaigns" / args.campaign / "analysis" / "figures"
    out.mkdir(parents=True, exist_ok=True)
    r, t, c, a = data["results"], data["trajectories"], data["components"], data["attempts"]
    fig_outcomes(r, out)
    fig_paired(r, out)
    fig_f2p(r, out)
    fig_component_roles(c, out)
    fig_component_matrix(c, out)
    fig_trajectory_mix(t, out)
    fig_effort(t, r, out)
    fig_build_test(a, t, out)
    failures = failure_rows(r, a, t, data["component_failures"])
    fig_failures(failures, r, out)
    fig_by_algorithm(r, out)
    tables_dir = out.parent / "tables"
    tables_dir.mkdir(exist_ok=True)
    tables(r, t, c, a, tables_dir)
    write_table(failures.drop(columns=["instance_id"]), tables_dir, "failures")
    print(f"wrote {out} and {tables_dir}")


if __name__ == "__main__":
    main()
