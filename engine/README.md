# Local VeritasAI Research Engine

The engine directory contains the Python research
implementation and FastAPI backend.

Requirements:
- Python 3.11
- Internet access for initial dataset and model downloads
- Sufficient storage for models and generated indexes

Initial environment setup from the repository root:

    cd engine
    python -m venv .venv
    .\.venv\Scripts\Activate.ps1
    python -m pip install --upgrade pip
    python -m pip install -r requirements.txt

Raw datasets, model caches, generated indexes and private
execution reports are intentionally excluded.

Inspect the configuration files and ingestion, processing,
retrieval and knowledge graph modules before generating
the required local artifacts.

The complete fresh-install workflow in this consolidated
repository has not yet been independently verified.

The public React dashboard does not require the Python
engine and uses recorded metadata snapshots.
