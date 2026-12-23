# AI-Powered Predictive Maintenance for Industrial Equipment

> **Alexandria National University · AI Platforms — Project 8**  
> End-to-end Predictive Maintenance & MLOps prototype on the **NASA C-MAPSS** turbofan degradation dataset (`FD001`).

## Status

- **Phase 0 (Complete):** Plan, architecture diagram, project proposal, task split, and repository scaffold.
- **Next:** Phase 1 — Data acquisition, dictionary, licence documentation, and EDA.

## Quick Links

- [Project Proposal](docs/project_proposal.md)
- [System Architecture](docs/architecture.md)
- [2-Person Task Split](docs/task_split.md)
- [Configuration](configs/config.yaml)

## Planned Structure

```text
predictive-maintenance-mlops/
├── api/          # FastAPI serving layer
├── configs/      # Central YAML configuration
├── dashboard/    # Streamlit monitoring & alert dashboard
├── docs/         # Proposal, architecture, data docs, slides, demo script
├── models/       # Local saved pipelines & model artifacts (git-ignored)
├── notebooks/    # 01_data_eda .. 05_api_demo (import from src/ only)
├── reports/      # Evaluation, MLOps & final reports + figures
├── scripts/      # Data download, automated retraining & utilities
├── simulator/    # Cycle-by-cycle test engine replay client
├── src/          # Reusable modules: data, features, training, inference, monitoring
└── tests/        # pytest unit & integration tests
```
