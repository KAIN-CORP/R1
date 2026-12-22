# R1 · Buck converter drift benchmark

A research workspace for distinguishing capacitor drift from benign load changes in a simulated DC to DC buck converter. It includes physical models, residual neural models, data generation and experiment notes.

## Getting started

Install Python with NumPy, SciPy and PyTorch in a virtual environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python week1_starter_split.py
```

On Linux or macOS, activate with `source .venv/bin/activate`. The starter script prints rollout errors and detection metrics. Other scripts in `src/` support later experiments and may expect generated data or results.

## Project map

- `buck_drift_project/` contains experiment scripts and scope notes.
- `src/` contains data generation, baselines and analysis scripts.
- `notes/` and `notebook_inbox/` hold research notes.
- `results/` contains experiment outputs.

See the [scope notes](buck_drift_project/W01_A1_week1_scope_and_split.md.txt) for the benchmark definition and metrics.

## Project information

See [CONTRIBUTING.md](CONTRIBUTING.md) and [SECURITY.md](SECURITY.md).

## License

No project license has been specified yet. Check with the maintainers before reusing or distributing the project.
