import math
import statistics
from collections import Counter


def percentile(values, percentage):
    values = [float(value) for value in values]

    if not values:
        raise ValueError("Values cannot be empty")

    if not 0 <= percentage <= 100:
        raise ValueError("Invalid percentile")

    if not all(math.isfinite(value) for value in values):
        raise ValueError("Non-finite measurement")

    values.sort()

    position = (len(values) - 1) * percentage / 100

    lower = math.floor(position)
    upper = math.ceil(position)

    if lower == upper:
        return values[lower]

    fraction = position - lower

    return (
        values[lower]
        + fraction * (values[upper] - values[lower])
    )


def latency_statistics(values):
    values = [float(value) for value in values]

    if not values:
        raise ValueError("Missing latency measurements")

    if any(
        not math.isfinite(value) or value < 0
        for value in values
    ):
        raise ValueError("Invalid latency measurement")

    return {
        "samples": len(values),
        "minimum_ms": round(min(values), 4),
        "maximum_ms": round(max(values), 4),
        "mean_ms": round(statistics.mean(values), 4),
        "median_ms": round(statistics.median(values), 4),
        "p95_ms": round(percentile(values, 95), 4),
        "standard_deviation_ms": round(
            statistics.pstdev(values), 4
        ),
    }


def summarize_events(events):
    if not events:
        raise ValueError("No monitoring events")

    statuses = Counter(
        event["status"] for event in events
    )

    successful = [
        event for event in events
        if event["status"] == "SUCCESS"
    ]

    return {
        "total_operations": len(events),
        "successful_operations": len(successful),
        "failed_operations": statuses.get("ERROR", 0),
        "success_rate_percent": round(
            len(successful) / len(events) * 100,
            4,
        ),
        "status_distribution": dict(statuses),
        "latency": (
            latency_statistics([
                event["duration_ms"]
                for event in successful
            ])
            if successful else None
        ),
    }
