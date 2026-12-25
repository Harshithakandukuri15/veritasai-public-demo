import { useMemo, useState } from "react";
import type { Data } from "./api";

const palette: Record<string, string> = {
  paper: "#a78bfa",
  author: "#38bdf8",
  concept: "#34d399",
  category: "#fbbf24",
  topic: "#f472b6"
};

export function GraphView({ graph }: { graph: Data }) {
  const [selected, setSelected] = useState<Data | null>(null);
  const [zoom, setZoom] = useState(1);
  const [kind, setKind] = useState("all");

  const nodes: Data[] = graph.nodes || [];
  const edges: Data[] = graph.edges || [];

  const positions = useMemo(() => {
    const result = new Map<string, { x: number; y: number }>();

    const papers = nodes.filter(node => node.kind === "paper");
    const others = nodes.filter(node => node.kind !== "paper");

    papers.forEach((node, index) => {
      const angle = index * Math.PI * 2 / Math.max(1, papers.length);

      result.set(node.id, {
        x: 400 + Math.cos(angle) * 145,
        y: 280 + Math.sin(angle) * 125
      });
    });

    others.forEach((node, index) => {
      const angle = index * Math.PI * 2 / Math.max(1, others.length);
      const radius = 200 + (index % 3) * 25;

      result.set(node.id, {
        x: 400 + Math.cos(angle) * radius,
        y: 280 + Math.sin(angle) * radius
      });
    });

    return result;
  }, [nodes]);

  const visible = new Set(
    nodes.filter(node =>
      kind === "all" ||
      node.kind === kind ||
      node.kind === "paper"
    ).map(node => node.id)
  );

  const related = selected
    ? new Set([
        selected.id,
        ...edges.filter(edge =>
          edge.source === selected.id ||
          edge.target === selected.id
        ).map(edge =>
          edge.source === selected.id
            ? edge.target
            : edge.source
        )
      ])
    : null;

  return (
    <>
      <div className="toolbar">
        <select value={kind}
                onChange={event => {
                  setKind(event.target.value);
                  setSelected(null);
                }}>
          <option value="all">All node types</option>
          {Object.keys(palette).map(value =>
            <option key={value} value={value}>{value}</option>
          )}
        </select>
        <button onClick={() =>
          setZoom(value => Math.min(2, value + 0.2))
        }>Zoom +</button>
        <button onClick={() =>
          setZoom(value => Math.max(0.6, value - 0.2))
        }>Zoom -</button>
        <button onClick={() => {
          setZoom(1);
          setSelected(null);
          setKind("all");
        }}>Reset</button>
      </div>

      <div className="graph-container">
        <svg viewBox="0 0 800 560"
             role="img"
             aria-label="Scientific knowledge graph">
          <g transform={`translate(400 280) scale(${zoom}) translate(-400 -280)`}>
            {edges.map((edge, index) => {
              const a = positions.get(edge.source);
              const b = positions.get(edge.target);

              if (!a || !b ||
                  !visible.has(edge.source) ||
                  !visible.has(edge.target)) return null;

              const highlighted = selected &&
                (edge.source === selected.id ||
                 edge.target === selected.id);

              return (
                <line key={index}
                  x1={a.x} y1={a.y}
                  x2={b.x} y2={b.y}
                  stroke={highlighted ? "#a78bfa" : "#475569"}
                  strokeWidth={highlighted ? 2 : 0.7}
                  opacity={related && !highlighted ? 0.12 : 0.65}
                />
              );
            })}

            {nodes.filter(node => visible.has(node.id))
              .map(node => {
                const position = positions.get(node.id)!;

                return (
                  <g key={node.id}
                     opacity={related && !related.has(node.id)
                       ? 0.15 : 1}
                     role="button"
                     tabIndex={0}
                     aria-label={node.label || node.id}
                     className="graph-node"
                     onClick={() => setSelected(node)}
                     onKeyDown={event => {
                       if (event.key === "Enter" ||
                           event.key === " ") {
                         event.preventDefault();
                         setSelected(node);
                       }
                     }}>
                    <circle
                      cx={position.x}
                      cy={position.y}
                      r={node.kind === "paper" ? 9 : 5}
                      fill={palette[node.kind] || "#94a3b8"}
                      stroke={selected?.id === node.id
                        ? "#ffffff" : "transparent"}
                      strokeWidth={2}
                    />
                    <title>{node.label || node.id}</title>
                  </g>
                );
              })}
          </g>
        </svg>
      </div>

      <div className="legend">
        {Object.entries(palette).map(([name, color]) => (
          <span key={name}>
            <i style={{ background: color }} /> {name}
          </span>
        ))}
      </div>

      {selected && (
        <div className="node-details">
          <small>{selected.kind}</small>
          <h3>{selected.label || selected.id}</h3>
          <p>Connected nodes: {Math.max(0, (related?.size || 1) - 1)}</p>
          <button onClick={() => setSelected(null)}>
            Clear selection
          </button>
        </div>
      )}
    </>
  );
}
