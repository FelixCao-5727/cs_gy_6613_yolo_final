# Repository guide

Use the [task routing table](README.md#task-routing) in the root README to find the implementation, inputs, and outputs for the current task. Open the relevant files first and widen the search when you need cross-feature context.

## Where changes belong

- Keep CLI commands and argument parsing in [`traffic_signs.py`](traffic_signs.py). Keep shared path resolution, configuration loading, and file helpers in [`project_runtime.py`](project_runtime.py).
- Put dataset download and preparation in [`dataset_preparation/`](dataset_preparation/), experiment execution and checkpoint recovery in [`training/`](training/), and metrics and robustness checks in [`evaluation/`](evaluation/).
- Put result summaries, Excel export, and its workbook template in [`reporting/`](reporting/). Keep Studio server code, HTML pages, and static files in [`studio/`](studio/). Studio static files live under [`studio/static/`](studio/static/), grouped by type.
- Keep experiment settings in [`configs/`](configs/), helper commands in [`scripts/`](scripts/), regression tests in [`tests/`](tests/), and course materials in [`docs/`](docs/).

## Paths and verification

- Run the pipeline from the repository root with `uv run --locked python -m traffic_signs`. Python imports follow the top-level feature folders.
- Use the selected config to locate data and results. Raw datasets go in `data/raw/`, prepared datasets in `data/processed/`, and experiment artifacts in the config's `training.output` directory under `runs/` by default. Scope searches of datasets and generated runs to the files the task needs.
- Keep feature-owned resources alongside their loaders. After a move, check imports, resource paths, and README links. Update the routing table if a task's source or output location changes.
- For pipeline or Studio changes, run `uv run --locked python -m unittest discover -s tests` from the repository root. Use `plan` with the selected config to check routing without starting training.
