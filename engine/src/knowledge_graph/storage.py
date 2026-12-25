import json
import hashlib

import networkx as nx


def file_hash(path):
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def export_graph(graph, directory):
    directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    payload = {
        "nodes": [
            {
                "id": identifier,
                **attributes,
            }
            for identifier, attributes
            in graph.nodes(data=True)
        ],
        "edges": [
            {
                "source": first,
                "target": second,
                **attributes,
            }
            for first, second, attributes
            in graph.edges(data=True)
        ],
    }

    json_path = directory / "graph.json"
    graphml_path = directory / "graph.graphml"

    json_path.write_text(
        json.dumps(
            payload,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    nx.write_graphml(
        graph,
        graphml_path,
    )

    return {
        "graph_json": json_path,
        "graphml": graphml_path,
    }


def load_graph(path):
    payload = json.loads(
        path.read_text(encoding="utf-8")
    )

    graph = nx.Graph()

    for item in payload["nodes"]:
        attributes = dict(item)
        identifier = attributes.pop("id")

        graph.add_node(
            identifier,
            **attributes,
        )

    for item in payload["edges"]:
        attributes = dict(item)

        first = attributes.pop("source")
        second = attributes.pop("target")

        if first not in graph or second not in graph:
            raise ValueError("Dangling graph edge")

        graph.add_edge(
            first,
            second,
            **attributes,
        )

    return graph
