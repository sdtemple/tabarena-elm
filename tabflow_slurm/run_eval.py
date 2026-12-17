"""Evaluate TabArena baseline and custom ELM methods from a single results folder."""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import pandas as pd
from tabarena.nips2025_utils.fetch_metadata import load_task_metadata

from simple_evaluation.run_eval_for_new_model import ModelMetadata, run_eval_for_new_models

# Maps a `--dataset` choice to the `subset` names understood by
# `tabarena.nips2025_utils.compare.subset_tasks`.
DATASET_SUBSETS = {
    "all": ["binary", "multiclass", "regression"],
    "binary": ["binary"],
    "multiclass": ["multiclass"],
    "regression": ["regression"],
}


def _contains_results_pkl(path: Path) -> bool:
    """Check whether `results.pkl` exists anywhere under `path`, following symlinks.

    `Path.rglob`/`Path.glob` do not descend into symlinked subdirectories on Python
    < 3.13, which would silently miss results laid out via symlinked method/config/
    task folders, so this walks with `followlinks=True` instead.

    Parameters
    ----------
    path : Path
        Example call: `_contains_results_pkl(Path("/lustre/scratch5/sdtemple/output/method_a/data"))`
    """
    for _, _, filenames in os.walk(path, followlinks=True):
        if any(name.endswith("results.pkl") for name in filenames):
            return True
    return False


def _method_data_dir_if_present(results_dir: Path, method: str) -> Path | None:
    """Return `results_dir/<method>/data` if it has a raw result, printing progress.

    This check can be slow on a network filesystem for a method with few or zero
    results, since it has to walk its entire (possibly symlinked) subtree to confirm
    there is nothing there, so it prints before and after each check with timing.
    """
    data_dir = results_dir / method / "data"
    if not data_dir.is_dir():
        return None

    print(f"Checking '{method}' for results...", flush=True)
    start = time.monotonic()
    found = _contains_results_pkl(data_dir)
    elapsed = time.monotonic() - start
    status = "found results" if found else "no results.pkl found"
    print(f"  '{method}': {status} ({elapsed:.1f}s)", flush=True)
    return data_dir if found else None


def discover_methods(results_dir: Path) -> list[str]:
    """Find method subfolders of `results_dir` that have at least one raw result.

    Parameters
    ----------
    results_dir : Path
        Folder containing one subfolder per method, each with a `data/` directory
        of raw `results.pkl` files (the layout `ModelMetadata.path_raw` expects).

    Returns:
    -------
    list[str]
        Example call: `discover_methods(Path("/lustre/scratch5/sdtemple/output/all_methods"))`
    """
    methods = []
    for child in sorted(results_dir.iterdir()):
        if not child.is_dir():
            continue
        if _method_data_dir_if_present(results_dir, child.name) is not None:
            methods.append(child.name)
    return methods


def find_missing_results(results_dir: Path, methods: list[str]) -> pd.DataFrame:
    """Report (method, config, task, repeat, fold) combinations with no `results.pkl`.

    The reference task grid is the set of task ids actually observed somewhere in
    `results_dir` (across all methods and configs), crossed with each task's expected
    (repeat, fold) count from `load_task_metadata`. This also catches a run that failed
    before writing anything (missing directory), not just a missing leaf file, since a
    task is still "expected" for a (method, config) as long as some other method/config
    completed it. A task genuinely never scheduled for a method (e.g. due to a method's
    own compute constraints) will be misreported as missing, since that cannot be
    distinguished from a crash using only what is on disk.

    Parameters
    ----------
    results_dir : Path
        Folder containing one subfolder per method, each with a raw
        `data/<config>/<tid>/<repeat>_<fold>/results.pkl` layout.
    methods : list[str]
        Method subfolder names to check.

    Returns:
    -------
    pd.DataFrame
        One row per missing (method, config, tid, dataset, problem_type, repeat, fold).
        Example call:
        `find_missing_results(Path("/lustre/scratch5/sdtemple/output/all"), ["LightGBM", "elm_pr_cpu"])`
    """
    task_metadata = load_task_metadata().set_index("tid")[
        ["dataset", "problem_type", "n_folds", "n_repeats"]
    ]

    method_configs, observed_tids = _scan_method_configs(results_dir, methods)
    observed_tids &= set(task_metadata.index)

    missing_rows = []
    for method, configs in method_configs.items():
        print(f"Checking for missing results: '{method}' ({len(configs)} config(s))...", flush=True)
        start = time.monotonic()
        data_dir = results_dir / method / "data"
        method_missing_rows = []
        for config in configs:
            method_missing_rows += _missing_rows_for_config(
                config_dir=data_dir / config,
                method=method,
                config=config,
                tids=observed_tids,
                task_metadata=task_metadata,
            )
        missing_rows += method_missing_rows
        elapsed = time.monotonic() - start
        print(f"  '{method}': {len(method_missing_rows)} missing row(s) ({elapsed:.1f}s)", flush=True)

    return pd.DataFrame(
        missing_rows,
        columns=["method", "config", "tid", "dataset", "problem_type", "repeat", "fold"],
    )


def _scan_method_configs(
    results_dir: Path, methods: list[str]
) -> tuple[dict[str, list[str]], set[int]]:
    """Return each method's config names and the set of task ids observed anywhere."""
    method_configs: dict[str, list[str]] = {}
    observed_tids: set[int] = set()
    for method in methods:
        data_dir = results_dir / method / "data"
        if not data_dir.is_dir():
            continue
        print(f"Scanning configs for '{method}'...", flush=True)
        start = time.monotonic()
        configs = sorted(p.name for p in data_dir.iterdir() if p.is_dir())
        method_configs[method] = configs
        for config in configs:
            for tid_dir in (data_dir / config).iterdir():
                if tid_dir.is_dir() and tid_dir.name.isdigit():
                    observed_tids.add(int(tid_dir.name))
        elapsed = time.monotonic() - start
        print(f"  '{method}': {len(configs)} config(s) found ({elapsed:.1f}s)", flush=True)
    return method_configs, observed_tids


def _missing_rows_for_config(
    config_dir: Path,
    method: str,
    config: str,
    tids: set[int],
    task_metadata: pd.DataFrame,
) -> list[dict]:
    """List missing (task, repeat, fold) combinations for one (method, config) pair."""
    missing_rows = []
    for tid in sorted(tids):
        dataset, problem_type, n_folds, n_repeats = task_metadata.loc[tid]
        tid_dir = config_dir / str(tid)
        for repeat in range(n_repeats):
            for fold in range(n_folds):
                if not (tid_dir / f"{repeat}_{fold}" / "results.pkl").exists():
                    missing_rows.append(
                        dict(
                            method=method,
                            config=config,
                            tid=tid,
                            dataset=dataset,
                            problem_type=problem_type,
                            repeat=repeat,
                            fold=fold,
                        )
                    )
    return missing_rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate TabArena baseline and custom ELM results that all live as "
            "method subfolders of a single results directory."
        )
    )
    parser.add_argument(
        "--results_dir",
        type=str,
        required=True,
        help=(
            "Folder containing one subfolder per method (TabArena baselines and "
            "new ELM CPU/GPU runs), each holding raw `data/<task>/<fold>/results.pkl` files."
        ),
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="all",
        choices=["binary", "multiclass", "regression", "all"],
        help="Dataset subset to evaluate. 'all' evaluates binary, multiclass, and regression separately.",
    )
    parser.add_argument(
        "--methods",
        nargs="+",
        type=str,
        default=["all"],
        help=(
            "Method subfolder names (under `--results_dir`) to evaluate. Defaults to "
            "['all'], which discovers every subfolder that has at least one raw result."
        ),
    )
    parser.add_argument(
        "--fig_output_dir",
        type=str,
        default=None,
        help="Directory to write evaluation figures/leaderboards to. Defaults to "
        "`evals/<results_dir name>/<dataset>` next to this script.",
    )
    parser.add_argument(
        "--skip_missing_report",
        action="store_true",
        help="Skip scanning for missing (method, config, task, fold) results.pkl files. "
        "That scan can be slow on a large/networked results_dir; use this to go "
        "straight to evaluation.",
    )
    parser.add_argument(
        "--cache_path",
        type=str,
        default=None,
        help="Optional TABARENA_CACHE directory. On an offline compute node, this must "
        "already contain the official paper results (see prefetch_paper_results.py, run "
        "once from a node with internet access, pointed at this same path).",
    )
    parser.add_argument(
        "--no_paper_comparison",
        action="store_true",
        help="Compare only the methods in --results_dir against each other, skipping "
        "the official TabArena paper baselines entirely (no S3 download; avoids "
        "comparing against results measured on different compute infrastructure).",
    )
    parser.add_argument(
        "--drop_incomplete_tasks",
        action="store_true",
        help="Drop any (dataset, fold) task missing a result for at least one compared "
        "method, instead of raising. Dropped tasks are written to "
        "dropped_incomplete_tasks.csv next to each leaderboard.",
    )

    args = parser.parse_args()
    results_dir = Path(args.results_dir)

    if args.methods == ["all"]:
        methods = discover_methods(results_dir)
        print(f"Evaluating methods: {methods}")
        models = [
            ModelMetadata(path_raw=results_dir / method, method=method, only_load_cache=False)
            for method in methods
        ]
    else:
        methods = args.methods
        print(f"Evaluating methods: {methods}")
        models = []
        for method in methods:
            if _method_data_dir_if_present(results_dir, method) is None:
                print(f"Skipping '{method}': no results.pkl files found under {results_dir / method / 'data'}")
                continue
            models.append(
                ModelMetadata(path_raw=results_dir / method, method=method, only_load_cache=False)
            )

    if not models:
        raise ValueError(f"No methods with results found under {results_dir}")

    fig_dir = args.fig_output_dir
    fig_dir = Path(fig_dir) if fig_dir else Path(__file__).parent / "evals" / results_dir.name / args.dataset
    fig_dir.mkdir(parents=True, exist_ok=True)
    print("FIGS:", fig_dir)

    if args.skip_missing_report:
        print("Skipping missing-results scan (--skip_missing_report).")
    else:
        missing_results = find_missing_results(results_dir, methods)
        missing_results_path = fig_dir / "missing_results.csv"
        missing_results.to_csv(missing_results_path, index=False)
        print(
            f"{len(missing_results)} missing (method, config, task, repeat, fold) "
            f"rows written to {missing_results_path}"
        )
        if not missing_results.empty:
            print(
                missing_results.groupby(["method", "problem_type"])
                .size()
                .rename("num_missing")
                .reset_index()
                .to_string(index=False)
            )

    extra_subsets = [[subset] for subset in DATASET_SUBSETS[args.dataset]]

    df = run_eval_for_new_models(
        models,
        fig_output_dir=fig_dir,
        extra_subsets=extra_subsets,
        cache_path=args.cache_path,
        include_paper_results=not args.no_paper_comparison,
        drop_incomplete_tasks=args.drop_incomplete_tasks,
    )

    df = pd.concat(df)

    config_results = (
        df.groupby(["dataset", "fold", "method"], as_index=False)
        .mean(numeric_only=True)
    )

    best_idx = (
        config_results
        .groupby(["dataset", "fold"])["metric_error_val"]
        .idxmin()
    )

    selected = config_results.loc[best_idx].sort_values(["dataset", "fold"])

    win_counts = (
        selected.groupby(["dataset", "method"])
        .size()
        .rename("num_folds_selected")
        .reset_index()
    )

    winning_configs = (
        win_counts.sort_values(["dataset", "num_folds_selected"], ascending=[True, False])
        .groupby("dataset", as_index=False)
        .first()
    )

    print(winning_configs)
