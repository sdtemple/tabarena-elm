"""Code to use pre-defined benchmark environment and setup slurm jobs for (parallel) scheduling."""

from __future__ import annotations

from tabflow_slurm.setup_slurm_base import BenchmarkSetup
from datetime import datetime

base_path = "/users/sdtemple/"
storage_path = "/netscratch/sdtemple/"
env = ".venv-selene"
partial_path = "rvfl-proj/eiviani/tabarena-elm"
suffix = "sklearn_elm"
formatted_date = datetime.today().strftime("%y%m%d")

# # -- ELM Benchmark 07/30/2026
BenchmarkSetup(
    base_path = base_path,
    storage_path = storage_path,
    python_from_base_path = f"{partial_path}/{env}/bin/python",
    run_script_from_base_path = (
        f"{partial_path}/tabflow_slurm/run_tabarena_experiment_torch.py"
    ),
    benchmark_name=f"elm_experiment_{formatted_date}_gpu_{suffix}",
    openml_cache_from_base_path = f"{partial_path}/tabflow_slurm/openml-cache",
    configs_path_from_base_path = (
        f"{partial_path}/tabflow_slurm/benchmark_configs_"
    ),
    slurm_gpu_partition = "standard",
    # slurm_extra_gres = False,
    models = [
        ("ELMGPU", "all"),
        ("RVFLGPU", "all"),
    ],
    num_gpus=1,
    configs_per_job=400,
    tabarena_lite=False,
    n_random_configs=100,
    sequential_local_fold_fitting=True
).setup_jobs()
