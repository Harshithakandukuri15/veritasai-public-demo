import hashlib
from collections import Counter

import networkx as nx


def node_id(kind, value):
    normalized = " ".join(
        str(value).strip().split()
    )

    if kind == "paper":
        return "paper:" + normalized

    digest = hashlib.sha256(
        normalized.casefold().encode("utf-8")
    ).hexdigest()

    return kind + ":" + digest


def build_graph(papers, concepts):
    graph = nx.Graph()

    paper_ids = [
        paper["paper_id"]
        for paper in papers
    ]

    if len(paper_ids) != len(set(paper_ids)):
        raise ValueError("Duplicate paper identifiers")

    for paper in papers:
        pid = node_id(
            "paper",
            paper["paper_id"],
        )

        graph.add_node(
            pid,
            kind="paper",
            label=paper["title"],
            paper_id=paper["paper_id"],
            url=str(paper["url"]),
            published=str(paper["published"]),
        )

        for author in paper["authors"]:
            aid = node_id("author", author)

            graph.add_node(
                aid,
                kind="author",
                label=author,
            )

            graph.add_edge(
                pid,
                aid,
                relation="AUTHORED_BY",
                weight=1.0,
            )

        for topic in paper["topics"]:
            tid = node_id("topic", topic)

            graph.add_node(
                tid,
                kind="topic",
                label=topic,
            )

            graph.add_edge(
                pid,
                tid,
                relation="HAS_TOPIC",
                weight=0.3,
            )

        for category in paper["categories"]:
            cid = node_id(
                "category", category
            )

            graph.add_node(
                cid,
                kind="category",
                label=category,
            )

            graph.add_edge(
                pid,
                cid,
                relation="HAS_CATEGORY",
                weight=0.2,
            )

        for item in concepts.get(
            paper["paper_id"], []
        ):
            concept = item["concept"]

            cid = node_id(
                "concept", concept
            )

            graph.add_node(
                cid,
                kind="concept",
                label=concept,
            )

            graph.add_edge(
                pid,
                cid,
                relation="MENTIONS_CONCEPT",
                weight=float(item["weight"]),
            )

    return graph


def graph_statistics(graph):
    node_counts = Counter(
        attributes["kind"]
        for _, attributes
        in graph.nodes(data=True)
    )

    relationship_counts = Counter(
        attributes["relation"]
        for _, _, attributes
        in graph.edges(data=True)
    )

    components = list(
        nx.connected_components(graph)
    )

    return {
        "nodes": graph.number_of_nodes(),
        "edges": graph.number_of_edges(),
        "node_types": dict(node_counts),
        "relationship_types": dict(
            relationship_counts
        ),
        "connected_components": len(components),
        "largest_component_nodes": max(
            (len(item) for item in components),
            default=0,
        ),
        "isolated_nodes": len(
            list(nx.isolates(graph))
        ),
        "density": float(nx.density(graph)),
    }


def shared_relationships(
    graph,
    first_paper,
    second_paper,
):
    first = node_id("paper", first_paper)
    second = node_id("paper", second_paper)

    if first not in graph or second not in graph:
        return []

    common = set(
        graph.neighbors(first)
    ).intersection(
        graph.neighbors(second)
    )

    results = []

    for identifier in sorted(common):
        item = graph.nodes[identifier]

        results.append({
            "node_id": identifier,
            "kind": item["kind"],
            "label": item["label"],
        })

    return results
