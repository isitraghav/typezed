# Our paper: material behind the tables

Public summary of every result: [../../RESULTS.md](../../RESULTS.md). This folder holds the detail and the data.

| file | contents |
|---|---|
| [ABLATIONS.md](ABLATIONS.md) | component ablations, desktop and mobile (12k-step training runs, validation users) |
| [ID_SCALING.md](ID_SCALING.md) | 1:N identification up to 113k people, error analysis, the per-person loss experiment |
| [IMPROVEMENT_SCREENS.md](IMPROVEMENT_SCREENS.md) | how the final mobile ensemble was chosen, and the changes that were tried and dropped |
| `data/` | JSON and logs behind the tables: bootstrap (`bootstrap/`, `bootstrap_mobile_*.json`), identification (`id_scaling_*`, `id_ensemble_desktop.json`) |

Reproduction: [../../REPRODUCE.md](../../REPRODUCE.md). `internal/` holds private working notes and is not published.
