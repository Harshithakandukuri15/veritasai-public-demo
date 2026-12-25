import json
from functools import cached_property

from src.settings import PROJECT_ROOT
from src.evaluation.system_summary import REPORTS


class ReportRepository:
    def __init__(self, root=PROJECT_ROOT):
        self.root = root

    def read_json(self, relative_path):
        path = self.root / relative_path

        return json.loads(
            path.read_text(encoding="utf-8-sig")
        )

    @property
    def report_names(self):
        return {
            **REPORTS,
            "observability": (
                "phase09_observability_report.json"
            ),
        }

    def report(self, name):
        if name not in self.report_names:
            raise KeyError("Unknown report")

        return self.read_json(
            "outputs/" + self.report_names[name]
        )

    def reports(self):
        return {
            name: self.report(name)
            for name in self.report_names
        }

    @cached_property
    def papers(self):
        path = (
            self.root
            / "data/raw/scientific_papers.jsonl"
        )

        with path.open(encoding="utf-8-sig") as stream:
            return [
                json.loads(line)
                for line in stream
                if line.strip()
            ]

    def paper_page(
        self,
        page=1,
        page_size=20,
        topic=None,
        query=None,
    ):
        records = self.papers

        if topic:
            records = [
                item for item in records
                if topic in item.get("topics", [])
            ]

        if query:
            query = query.casefold()

            records = [
                item for item in records
                if query in item.get(
                    "title", ""
                ).casefold()
                or query in item.get(
                    "abstract", ""
                ).casefold()
            ]

        start = (page - 1) * page_size

        return {
            "page": page,
            "page_size": page_size,
            "total": len(records),
            "total_pages": (
                len(records) + page_size - 1
            ) // page_size,
            "items": records[start:start + page_size],
        }

    def overview(self):
        return self.read_json(
            "outputs/observability/dashboard_summary.json"
        )

    def evaluation(self):
        return self.read_json(
            "outputs/observability/evaluation_summary.json"
        )

    def traces(self):
        return self.read_json(
            "outputs/observability/execution_traces.json"
        )

    def graph(self, limit=100):
        graph = self.read_json(
            "data/indexes/knowledge_graph/graph.json"
        )

        nodes = graph["nodes"]
        edges = graph["edges"]

        paper_nodes = [
            node for node in nodes
            if node.get("kind") == "paper"
        ]

        other_nodes = [
            node for node in nodes
            if node.get("kind") != "paper"
        ]

        paper_limit = max(1, limit // 3)

        selected = paper_nodes[:paper_limit]

        selected_ids = {
            node["id"] for node in selected
        }

        neighbors = set()

        for edge in edges:
            if edge["source"] in selected_ids:
                neighbors.add(edge["target"])

            if edge["target"] in selected_ids:
                neighbors.add(edge["source"])

        selected.extend([
            node for node in other_nodes
            if node["id"] in neighbors
        ][:limit - len(selected)])

        identifiers = {
            node["id"] for node in selected
        }

        selected_edges = [
            edge for edge in edges
            if edge["source"] in identifiers
            and edge["target"] in identifiers
        ]

        return {
            "nodes": selected,
            "edges": selected_edges,
            "displayed_nodes": len(selected),
            "displayed_edges": len(selected_edges),
            "total_nodes": len(nodes),
            "total_edges": len(edges),
            "is_sample": len(selected) < len(nodes),
        }
