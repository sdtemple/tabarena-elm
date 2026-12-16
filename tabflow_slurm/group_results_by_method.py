"""Symlink a flat experiment's config folders into per-method subfolders.

A raw TabArena experiment run (e.g. from `run_tabarena_experiment.py`) writes every
method's config results into one shared `data/` directory, distinguished only by a
method-name prefix on each config folder's name (e.g. `elm_pr_c1_BAG_L1`). `run_eval.py`
instead expects one subfolder per method, each with its own `data/` directory. This
script bridges the two by symlinking (not copying) each method's matching config
folders into that per-method layout.
"""

from __future__ import annotations

import argparse
from pathlib import Path

# The standard TabArena baselines plus the new ELM/RVFL methods, as prefixes of their
# config folder names under a flat experiment's `data/` directory.
DEFAULT_METHODS = [
    "ExtraTrees",
    "RVFLPR",
    "ELMPR",
    "RVFLGPU",
    "ELMGPU",
    "xRFM",
    "ModernNCA",
    "LinearModel",
    "XGBoost",
    "RandomForest",
    "LightGBM",
    "ExplainableBM",
    "NeuralNetTorch",
    "TA-TabM",
    "CatBoost",
    "NeuralNetFastAI",
    "TA-RealMLP",
    "KNeighbors",
]


def link_method_configs(source_data_dir: Path, results_dir: Path, methods: list[str]) -> None:
    """Symlink each method's config folders from a flat `data/` dir into its own subfolder.

    A config folder is assigned to whichever method name it starts with; if more than
    one method name matches (e.g. "elm_pr" and "elm_pr_torch" both prefix the same
    folder), the longest one wins, so `methods` can be passed in any order.

    Parameters
    ----------
    source_data_dir : Path
        A flat experiment output `data/` directory holding `<method>_<config>/<tid>/...`
        folders for potentially many methods mixed together.
    results_dir : Path
        The consolidated folder `run_eval.py --results_dir` expects: one subfolder per
        method, each with its own `data/` directory.
    methods : list[str]
        Method names to group config folders by.

    Example call
    ------------
    `link_method_configs(Path("/lustre/.../elm_experiment/data"),
    Path("/lustre/.../all_methods"), ["elm_pr", "rvfl_pr"])`
    """
    config_dirs = sorted(p for p in source_data_dir.iterdir() if p.is_dir())
    methods_by_length = sorted(methods, key=len, reverse=True)

    num_linked = dict.fromkeys(methods, 0)
    for config_dir in config_dirs:
        method = next((m for m in methods_by_length if config_dir.name.startswith(m)), None)
        if method is None:
            continue

        target_data_dir = results_dir / method / "data"
        target_data_dir.mkdir(parents=True, exist_ok=True)
        link_path = target_data_dir / config_dir.name
        if link_path.is_symlink() or link_path.exists():
            continue
        link_path.symlink_to(config_dir.resolve())
        num_linked[method] += 1

    for method, count in num_linked.items():
        print(f"'{method}': linked {count} new config folder(s) into {results_dir / method / 'data'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Symlink a flat experiment's config folders into the per-method subfolder "
            "layout `run_eval.py` expects."
        )
    )
    parser.add_argument(
        "--source_dir",
        type=str,
        required=True,
        help="Flat experiment output folder whose `data/` mixes multiple methods' configs together.",
    )
    parser.add_argument(
        "--results_dir",
        type=str,
        required=True,
        help="Consolidated folder to create/update with one symlinked subfolder per method.",
    )
    parser.add_argument(
        "--methods",
        nargs="+",
        type=str,
        default=DEFAULT_METHODS,
        help="Method names to group config folders by. Defaults to the standard TabArena "
        f"baselines plus the new ELM/RVFL methods: {DEFAULT_METHODS}.",
    )

    args = parser.parse_args()
    link_method_configs(
        source_data_dir=Path(args.source_dir) / "data",
        results_dir=Path(args.results_dir),
        methods=args.methods,
    )
