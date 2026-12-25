import {
  useEffect,
  useState,
  type ReactNode
} from "react";

import {
  AlertCircle,
  Download,
  ExternalLink,
  LoaderCircle,
  RefreshCw
} from "lucide-react";

import {
  ResponsiveContainer,
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend
} from "recharts";

import {
  api,
  downloadJson,
  type Data
} from "./api";

import { PUBLIC_DEMO } from "./demo";

export const COLORS = [
  "#a78bfa",
  "#38bdf8",
  "#34d399",
  "#fbbf24",
  "#f472b6"
];

export function fmt(value: unknown, digits = 2) {
  if (value === null || value === undefined) {
    return "N/A";
  }

  return typeof value === "number"
    ? value.toLocaleString("en-US", {
        maximumFractionDigits: digits
      })
    : String(value);
}

export function Panel({
  title,
  subtitle,
  children
}: {
  title: string;
  subtitle?: string;
  children: ReactNode;
}) {
  return (
    <section className="panel">
      <div className="panel-heading">
        <h2>{title}</h2>
        {subtitle && <p>{subtitle}</p>}
      </div>
      {children}
    </section>
  );
}

export function KPI({
  label,
  value,
  note,
  color = COLORS[0]
}: {
  label: string;
  value: unknown;
  note?: string;
  color?: string;
}) {
  return (
    <div className="kpi">
      <span>{label}</span>
      <strong style={{ color }}>{fmt(value)}</strong>
      <small>{note || "Measured project data"}</small>
    </div>
  );
}

export function ErrorBox({
  message
}: {
  message: string;
}) {
  return (
    <div className="error-box" role="alert">
      <AlertCircle size={18} />
      {message}
    </div>
  );
}

export function Loading() {
  return (
    <div className="loading" role="status">
      <LoaderCircle className="spin" />
      Processing research data...
    </div>
  );
}

export function useApi<T = Data>(
  endpoint: string
) {
  const [data, setData] = useState<T | null>(null);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(true);
  const [revision, setRevision] = useState(0);

  useEffect(() => {
    let active = true;

    setLoading(true);
    setError("");

    api<T>(endpoint)
      .then(value => {
        if (active) setData(value);
      })
      .catch(error => {
        if (active) setError(error.message);
      })
      .finally(() => {
        if (active) setLoading(false);
      });

    return () => { active = false; };
  }, [endpoint, revision]);

  return {
    data,
    error,
    loading,
    refresh: () => setRevision(value => value + 1)
  };
}

export function DataView({
  endpoint,
  children
}: {
  endpoint: string;
  children: (data: Data) => ReactNode;
}) {
  const { data, error, loading, refresh } =
    useApi(endpoint);

  if (loading) return <Loading />;

  if (error) {
    return (
      <>
        <ErrorBox message={error} />
        <button onClick={refresh}>
          <RefreshCw size={15} /> Retry
        </button>
      </>
    );
  }

  if (!data) return <p>No data available.</p>;

  return (
    <>
      <div className="toolbar">
        <span className="muted">
          {PUBLIC_DEMO ? "Recorded project data" : "API-connected data"}
        </span>
        <button onClick={refresh}>
          <RefreshCw size={15} /> Refresh
        </button>
        <button onClick={() =>
          downloadJson(
            `${endpoint.replaceAll("/", "-")}.json`,
            data
          )
        }>
          <Download size={15} /> Export JSON
        </button>
      </div>
      {children(data)}
    </>
  );
}

export function Chart({
  data,
  keys,
  xKey = "name"
}: {
  data: Data[];
  keys: string[];
  xKey?: string;
}) {
  if (!data.length) {
    return <p className="muted">No measurements available.</p>;
  }

  return (
    <div className="chart">
      <ResponsiveContainer width="100%" height="100%">
        <BarChart data={data}>
          <CartesianGrid
            strokeDasharray="3 4"
            stroke="#334155"
            vertical={false}
          />
          <XAxis
            dataKey={xKey}
            stroke="#94a3b8"
            fontSize={11}
          />
          <YAxis stroke="#94a3b8" fontSize={11} />
          <Tooltip contentStyle={{
            background: "#111827",
            border: "1px solid #334155",
            borderRadius: 8,
            color: "#e2e8f0"
          }} />
          <Legend />
          {keys.map((key, index) => (
            <Bar
              key={key}
              dataKey={key}
              fill={COLORS[index % COLORS.length]}
              radius={[5, 5, 0, 0]}
            />
          ))}
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}

export function JsonView({ data }: { data: unknown }) {
  return (
    <pre className="json-view">
      {JSON.stringify(data, null, 2)}
    </pre>
  );
}

export function PaperCard({
  paper
}: {
  paper: Data;
}) {
  const validUrl =
    typeof paper.url === "string" &&
    /^https?:\/\//i.test(paper.url);

  return (
    <article className="paper">
      <div className="paper-meta">
        <span>{paper.citation_id || paper.paper_id}</span>
        {paper.rank && <span>Rank {paper.rank}</span>}
        {typeof paper.score === "number" &&
          <span>Score {fmt(paper.score, 4)}</span>}
      </div>
      <h3>{paper.title || "Scientific source"}</h3>
      {Array.isArray(paper.authors) &&
        <p className="muted">
          {paper.authors.slice(0, 4).join(", ")}
        </p>}
      <p>{paper.text || paper.abstract ||
          paper.evidence_text || ""}</p>
      <div className="paper-meta">
        {(paper.topics || []).map((topic: string) => (
          <span key={topic}>{topic.replaceAll("_", " ")}</span>
        ))}
      </div>
      {validUrl &&
        <a href={paper.url}
           target="_blank"
           rel="noopener noreferrer">
          Open scientific source <ExternalLink size={14} />
        </a>}
    </article>
  );
}
