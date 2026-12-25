import json
import time
import uuid
import threading
from pathlib import Path
from datetime import datetime, timezone

import psutil


class TraceRecorder:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.process = psutil.Process()
        self.events = []
        self.lock = threading.Lock()
        self.run_id = uuid.uuid4().hex

    def execute(
        self,
        operation,
        function,
        *args,
        **kwargs,
    ):
        if not isinstance(operation, str):
            raise ValueError("Invalid operation name")

        if not operation.strip():
            raise ValueError("Empty operation name")

        trace_id = uuid.uuid4().hex

        memory_before = (
            self.process.memory_info().rss
        )

        cpu_before = time.process_time()
        started = time.perf_counter()

        status = "SUCCESS"
        error_type = None

        try:
            return function(*args, **kwargs)

        except Exception as error:
            status = "ERROR"
            error_type = type(error).__name__
            raise

        finally:
            duration = (
                time.perf_counter() - started
            ) * 1000

            memory_after = (
                self.process.memory_info().rss
            )

            event = {
                "run_id": self.run_id,
                "trace_id": trace_id,
                "timestamp": datetime.now(
                    timezone.utc
                ).isoformat(),
                "operation": operation,
                "status": status,
                "duration_ms": round(duration, 4),
                "cpu_time_ms": round(
                    (time.process_time() - cpu_before)
                    * 1000,
                    4,
                ),
                "memory_before_mb": round(
                    memory_before / 1024**2,
                    4,
                ),
                "memory_after_mb": round(
                    memory_after / 1024**2,
                    4,
                ),
                "memory_change_mb": round(
                    (memory_after - memory_before)
                    / 1024**2,
                    4,
                ),
                "error_type": error_type,
            }

            with self.lock:
                self.events.append(event)

                with self.path.open(
                    "a",
                    encoding="utf-8",
                ) as stream:
                    stream.write(
                        json.dumps(
                            event,
                            allow_nan=False,
                        ) + "\n"
                    )
