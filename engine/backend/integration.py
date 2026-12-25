import json
import os
import socket
import subprocess
import sys
import time
from datetime import datetime, timezone

import httpx

from src.settings import PROJECT_ROOT


def run():
    started = time.perf_counter()

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]

    base = f"http://127.0.0.1:{port}"

    log_path = (
        PROJECT_ROOT / "logs/phase10_api_server.log"
    )

    output = PROJECT_ROOT / "outputs/api"
    output.mkdir(parents=True, exist_ok=True)

    results = []
    payloads = {}

    with log_path.open(
        "w",
        encoding="utf-8",
    ) as log:

        process = subprocess.Popen(
            [
                sys.executable,
                "-u",
                "-m",
                "uvicorn",
                "backend.main:app",
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
                "--workers",
                "1",
            ],
            cwd=str(PROJECT_ROOT),
            env=os.environ.copy(),
            stdout=log,
            stderr=subprocess.STDOUT,
        )

        try:
            with httpx.Client(
                base_url=base,
                timeout=120,
                trust_env=False,
            ) as client:

                print(
                    "Waiting for API model initialization...",
                    flush=True,
                )

                deadline = time.monotonic() + 180

                while time.monotonic() < deadline:
                    if process.poll() is not None:
                        raise RuntimeError(
                            "API server exited. See server log."
                        )

                    try:
                        response = client.get(
                            "/api/v1/health",
                            timeout=2,
                        )

                        if response.status_code == 200:
                            break

                    except httpx.RequestError:
                        pass

                    time.sleep(2)

                else:
                    raise TimeoutError(
                        "API startup exceeded 180 seconds"
                    )

                startup_seconds = round(
                    time.perf_counter() - started,
                    3,
                )

                print(
                    "PASS: API server ready",
                    flush=True,
                )

                def check(
                    name,
                    method,
                    endpoint,
                    expected=200,
                    payload=None,
                ):
                    request_started = time.perf_counter()

                    kwargs = {}

                    if payload is not None:
                        kwargs["json"] = payload

                    response = client.request(
                        method,
                        endpoint,
                        **kwargs,
                    )

                    duration = round(
                        (
                            time.perf_counter()
                            - request_started
                        ) * 1000,
                        3,
                    )

                    assert response.status_code == expected, (
                        name,
                        response.status_code,
                        response.text[:500],
                    )

                    assert response.headers.get(
                        "X-Request-ID"
                    )

                    results.append({
                        "name": name,
                        "method": method,
                        "endpoint": endpoint,
                        "status_code": response.status_code,
                        "duration_ms": duration,
                        "passed": True,
                    })

                    print(
                        f"PASS: {name} ({duration} ms)",
                        flush=True,
                    )

                    if "application/json" in (
                        response.headers.get(
                            "content-type", ""
                        )
                    ):
                        payloads[name] = response.json()
                        return response.json()

                    return None

                for name in [
                    "health",
                    "overview",
                    "corpus",
                    "papers",
                    "graph",
                    "evaluation",
                    "monitoring",
                    "traces",
                    "mcp",
                    "reports",
                    "runtime",
                ]:
                    check(
                        name,
                        "GET",
                        f"/api/v1/{name}",
                    )

                check(
                    "individual_report",
                    "GET",
                    "/api/v1/reports/observability",
                )

                check(
                    "openapi",
                    "GET",
                    "/openapi.json",
                )

                check(
                    "swagger",
                    "GET",
                    "/docs",
                )

                for mode in [
                    "keyword",
                    "semantic",
                    "hybrid",
                    "graphrag",
                ]:
                    search = check(
                        f"search_{mode}",
                        "POST",
                        "/api/v1/search",
                        payload={
                            "query": (
                                "Retrieval augmented generation "
                                "and factual accuracy"
                            ),
                            "top_k": 5,
                            "mode": mode,
                        },
                    )

                    assert 0 < search["returned_papers"] <= 5

                    ids = [
                        item["paper_id"]
                        for item in search["papers"]
                    ]

                    assert len(ids) == len(set(ids))

                    assert all(
                        item.get("url")
                        for item in search["papers"]
                    )

                research = check(
                    "research",
                    "POST",
                    "/api/v1/research",
                    payload={
                        "question": (
                            "How can language models "
                            "reduce hallucinations?"
                        )
                    },
                )

                assert research["status"] != (
                    "VALIDATION_FAILED"
                )

                assert all(
                    research["validation"].values()
                )

                assert research["citations"]

                verification = check(
                    "verify",
                    "POST",
                    "/api/v1/verify",
                    payload={
                        "claim": (
                            "Retrieval augmented generation "
                            "can improve factual accuracy."
                        )
                    },
                )

                assert not verification["summary"][
                    "scientific_truth_established"
                ]

                assert verification["summary"][
                    "unique_sources"
                ] > 0

                check(
                    "invalid_search",
                    "POST",
                    "/api/v1/search",
                    expected=422,
                    payload={"query": ""},
                )

                check(
                    "invalid_limit",
                    "POST",
                    "/api/v1/search",
                    expected=422,
                    payload={
                        "query": "Research",
                        "top_k": 1000,
                    },
                )

                check(
                    "unknown_report",
                    "GET",
                    "/api/v1/reports/unknown",
                    expected=404,
                )

                check(
                    "invalid_page",
                    "GET",
                    "/api/v1/papers?page=0",
                    expected=422,
                )

                assert payloads["corpus"][
                    "paper_count"
                ] == 100

                assert payloads["monitoring"][
                    "status"
                ] == "PASS"

                report = {
                    "status": "PASS",
                    "generated_at": datetime.now(
                        timezone.utc
                    ).isoformat(),
                    "framework": "FastAPI",
                    "server": "Uvicorn",
                    "api_endpoints": 15,
                    "http_checks": len(results),
                    "passed_http_checks": len(results),
                    "failed_http_checks": 0,
                    "retrieval_modes_verified": 4,
                    "invalid_requests_rejected": 4,
                    "real_http_integration": True,
                    "startup_seconds": startup_seconds,
                    "paid_api_calls": 0,
                    "checks": results,
                    "total_seconds": round(
                        time.perf_counter() - started,
                        3,
                    ),
                }

                for filename, payload in [
                    ("http_results.json", results),
                    ("response_samples.json", payloads),
                ]:
                    (output / filename).write_text(
                        json.dumps(
                            payload,
                            indent=2,
                            ensure_ascii=False,
                            allow_nan=False,
                        ),
                        encoding="utf-8",
                    )

                (
                    PROJECT_ROOT
                    / "outputs/phase10_api_report.json"
                ).write_text(
                    json.dumps(report, indent=2),
                    encoding="utf-8",
                )

                print(json.dumps(report, indent=2))

                return report

        finally:
            process.terminate()

            try:
                process.wait(timeout=15)

            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


if __name__ == "__main__":
    run()
