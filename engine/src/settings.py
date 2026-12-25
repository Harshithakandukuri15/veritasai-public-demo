import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_settings() -> dict:
    path = PROJECT_ROOT / "config" / "settings.json"
    with path.open(encoding="utf-8") as file:
        return json.load(file)


def project_health() -> dict:
    settings = load_settings()
    return {
        "status": "ok",
        "project": settings["project"],
        "version": settings["version"],
        "environment": settings["environment"],
    }


if __name__ == "__main__":
    print(json.dumps(project_health(), indent=2))
