"""Pre-download TabArena's official paper baseline results for offline evaluation.

Run this once on a node with internet access before running `run_eval.py` on an
offline compute node. `compare_on_tabarena` always compares new results against every
official TabArena paper baseline method, downloading from S3 on demand if one isn't
cached locally yet; that download can't succeed from a node without internet. Running
this first caches everything to disk (under `TABARENA_CACHE`, or the default cache
location if unset) so the later offline run finds it all there already.
"""

from __future__ import annotations

import argparse
import os


def prefetch_paper_results(cache_path: str | None = None) -> None:
    """Download every official TabArena paper baseline method's results to the local cache.

    Parameters
    ----------
    cache_path : str | None
        Optional path to use as `TABARENA_CACHE`. Must match (or be reachable from) the
        `--cache_path` later passed to `run_eval.py` on the offline compute node. If
        None, uses the default cache location.

    Example call
    ------------
    `prefetch_paper_results("/lustre/scratch5/sdtemple/tabarena_cache")`
    """
    if cache_path is not None:
        os.environ["TABARENA_CACHE"] = cache_path
        print("Set cache to:", os.getenv("TABARENA_CACHE"))

    # Import here such that env var above is used correctly
    from tabarena.nips2025_utils.tabarena_context import TabArenaContext

    tabarena_context = TabArenaContext()
    print(f"Downloading paper results for {len(tabarena_context.methods)} method(s)...")
    tabarena_context.load_results_paper(download_results="auto")
    print("Done. Official paper results are now cached locally.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Pre-download TabArena's official paper baseline results for offline use."
    )
    parser.add_argument(
        "--cache_path",
        type=str,
        default=None,
        help="TABARENA_CACHE directory to download into. Pass the same path to "
        "run_eval.py's --cache_path on the offline compute node.",
    )

    args = parser.parse_args()
    prefetch_paper_results(cache_path=args.cache_path)
