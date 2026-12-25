from src.settings import load_settings, project_health


def test_project_name():
    assert load_settings()["project"] == "VeritasAI"


def test_project_version():
    assert load_settings()["version"] == "0.1.0"


def test_project_health():
    assert project_health()["status"] == "ok"


def test_chunk_configuration():
    research = load_settings()["research"]
    assert research["chunk_size"] > research["chunk_overlap"]


def test_retrieval_configuration():
    assert load_settings()["research"]["retrieval_top_k"] > 0


def test_security_configuration():
    assert load_settings()["security"]["store_api_keys_in_source"] is False
