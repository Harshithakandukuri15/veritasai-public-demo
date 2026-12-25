import { useState } from "react";
import {
  Search,
  Sparkles,
  ShieldCheck,
  ArrowRight,
  Download
} from "lucide-react";

import {
  api,
  downloadJson,
  type Data
} from "./api";

import {
  Panel,
  KPI,
  Chart,
  DataView,
  PaperCard,
  ErrorBox,
  Loading,
  JsonView,
  fmt,
  COLORS
} from "./components";

import { GraphView } from "./GraphView";
import { PUBLIC_DEMO } from "./demo";

function comparisonRows(comparisons: Data = {}) {
  return Object.entries(comparisons).map(([name, values]) => ({
    name,
    precision: values.precision_at_k,
    recall: values.recall_at_k,
    MRR: values.mrr ?? values.reciprocal_rank,
    nDCG: values.ndcg_at_k
  }));
}

export function Overview() {
  return (
    <DataView endpoint="overview">
      {data => {
        const reports = data.phase_reports || {};
        const monitor = data.monitoring || {};
        const evaluation = data.evaluation || {};

        return (
          <>
            <div className="hero">
              <div className="eyebrow">SCIENTIFIC DISCOVERY WORKSPACE</div>
              <h2>Explore. Investigate. Verify.</h2>
              <p>
                A unified environment for scientific retrieval,
                evidence-grounded research and AI evaluation.
              </p>
            </div>

            <div className="kpi-grid">
              <KPI label="Scientific papers"
                value={reports.ingestion?.unique_papers} />
              <KPI label="Embedding vectors"
                value={reports.embeddings?.vectors_generated}
                color={COLORS[1]} />
              <KPI label="Research agents"
                value={reports.agents?.specialized_agents}
                color={COLORS[2]} />
              <KPI label="MCP tools"
                value={reports.mcp?.tools_executed}
                color={COLORS[3]} />
            </div>

            <div className="two-column">
              <Panel title="Retrieval evaluation"
                     subtitle="Topic-label relevance benchmark">
                <Chart
                  data={comparisonRows(
                    evaluation.retrieval?.comparisons
                  )}
                  keys={["precision", "recall", "MRR", "nDCG"]}
                />
              </Panel>

              <Panel title="Research quality"
                     subtitle="Controlled benchmark results">
                <div className="mini-kpis">
                  <KPI label="Citation integrity"
                    value={`${fmt(monitor.citation_integrity_percent)}%`} />
                  <KPI label="Excerpt grounding"
                    value={`${fmt(monitor.excerpt_grounding_percent)}%`}
                    color={COLORS[2]} />
                  <KPI label="Research executions"
                    value={monitor.research_executions} />
                  <KPI label="Execution traces"
                    value={monitor.trace_events}
                    color={COLORS[1]} />
                </div>
              </Panel>
            </div>

            <Panel title="Research orchestration"
                   subtitle="LangGraph evidence-grounded workflow">
              <div className="workflow">
                {["Planner", "Retrieval", "Analyst", "Critic",
                  "Synthesis", "Supervisor"].map((name, index) => (
                  <div className="workflow-item" key={name}>
                    <span>{name}</span>
                    {index < 5 && <ArrowRight size={16} />}
                  </div>
                ))}
              </div>
              <p className="muted">
                The critic may request another retrieval attempt.
                The supervisor validates citations and evidence.
              </p>
            </Panel>

            <Panel title="Engineering checkpoints">
              <div className="status-grid">
                {Object.entries(reports).map(([name, report]: [string, any]) => (
                  <div key={name}>
                    <span>{name.replaceAll("_", " ")}</span>
                    <strong className={report.status === "PASS"
                      ? "success-text" : "warning-text"}>
                      {report.status}
                    </strong>
                  </div>
                ))}
              </div>
            </Panel>
          </>
        );
      }}
    </DataView>
  );
}

export function ResearchStudio() {
  const [question, setQuestion] = useState(
    "How can language models reduce hallucinations?"
  );
  const [result, setResult] = useState<Data | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");

  async function run() {
    setBusy(true);
    setError("");
    setResult(null);

    try {
      setResult(await api("research", { question }));
    } catch (error) {
      setError((error as Error).message);
    } finally {
      setBusy(false);
    }
  }

  return (
    <>
      <Panel title="Research question"
             subtitle="Extractive scientific synthesis with traceable sources">
        <form onSubmit={event => {
          event.preventDefault();
          void run();
        }}>
          <textarea aria-label="Research question"
            value={question}
            maxLength={2000}
            onChange={event => setQuestion(event.target.value)}
          />
          <button className="primary"
            disabled={busy || !question.trim()}>
            <Sparkles size={17} /> Run research
          </button>
        </form>
        <div className="suggestions">
          {[
            "How does retrieval augmented generation improve factual accuracy?",
            "How can knowledge graphs support scientific reasoning?",
            "How do autonomous AI agents perform complex planning?"
          ].map(value => (
            <button key={value}
              onClick={() => setQuestion(value)}>
              {value}
            </button>
          ))}
        </div>
      </Panel>

      {busy && <Loading />}
      {error && <ErrorBox message={error} />}

      {result && (
        <>
          <div className="kpi-grid">
            <KPI label="Workflow status" value={result.status} />
            <KPI label="Citations" value={result.citations?.length} />
            <KPI label="Agent executions" value={result.trace?.length} />
            <KPI label="Retrieval attempts" value={result.attempts} />
          </div>

          <Panel title="Research brief">
            <div className="research-answer">{result.answer}</div>
            <button onClick={() =>
              downloadJson("research-result.json", result)}>
              <Download size={15} /> Export research
            </button>
          </Panel>

          <Panel title="Scientific evidence">
            {(result.evidence || []).map((paper: Data) => (
              <PaperCard key={paper.paper_id} paper={paper} />
            ))}
          </Panel>

          <Panel title="Agent execution timeline">
            {(result.trace || []).map((step: Data, index: number) => (
              <div className="timeline" key={index}>
                <span className="timeline-dot" />
                <div>
                  <strong>{step.agent || step.operation}</strong>
                  <p>{step.status} - {fmt(step.duration_ms)} ms</p>
                </div>
              </div>
            ))}
          </Panel>

          <Panel title="Validation and limitations">
            <JsonView data={{
              validation: result.validation,
              limitations: result.limitations
            }} />
          </Panel>
        </>
      )}
    </>
  );
}

export function ScientificSearch() {
  const [query, setQuery] = useState("Retrieval augmented generation");
  const [mode, setMode] = useState("hybrid");
  const [topK, setTopK] = useState(5);
  const [result, setResult] = useState<Data | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");

  async function run() {
    setBusy(true);
    setError("");
    setResult(null);

    try {
      setResult(await api("search", {
        query, mode, top_k: topK
      }));
    } catch (error) {
      setError((error as Error).message);
    } finally {
      setBusy(false);
    }
  }

  return (
    <>
      <Panel title="Scientific literature search">
        <form onSubmit={event => {
          event.preventDefault();
          void run();
        }}>
          <input aria-label="Search query"
            value={query}
            maxLength={2000}
            onChange={event => setQuery(event.target.value)}
          />
          <div className="form-row">
            <label>
              Retrieval mode
              <select value={mode}
                onChange={event => setMode(event.target.value)}>
                <option value="keyword">Keyword / BM25</option>
                <option value="semantic">Semantic / Embeddings</option>
                <option value="hybrid">Hybrid / Rank fusion</option>
                <option value="graphrag">GraphRAG</option>
              </select>
            </label>
            <label>
              Maximum results
              <select value={topK}
                onChange={event => setTopK(Number(event.target.value))}>
                {[3, 5, 10].map(value =>
                  <option key={value}>{value}</option>
                )}
              </select>
            </label>
            <button className="primary"
              disabled={busy || !query.trim()}>
              <Search size={16} /> Search papers
            </button>
          </div>
        </form>
      </Panel>

      {busy && <Loading />}
      {error && <ErrorBox message={error} />}

      {result && (
        <Panel title={`${result.returned_papers} papers found`}
               subtitle={`Retrieval mode: ${result.mode}`}>
          {(result.papers || []).map((paper: Data) => (
            <PaperCard key={paper.paper_id} paper={paper} />
          ))}
        </Panel>
      )}
    </>
  );
}

export function KnowledgeGraph() {
  const [limit, setLimit] = useState(100);

  return (
    <>
      <div className="toolbar">
        <label>
          Graph sample size
          <select value={limit}
            onChange={event => setLimit(Number(event.target.value))}>
            {[30, 50, 100, 150].map(value =>
              <option key={value}>{value}</option>
            )}
          </select>
        </label>
      </div>

      <DataView endpoint={`graph?limit=${limit}`}>
        {data => (
          <>
            <div className="kpi-grid">
              <KPI label="Total nodes" value={data.total_nodes} />
              <KPI label="Total relationships" value={data.total_edges} />
              <KPI label="Displayed nodes" value={data.displayed_nodes} />
              <KPI label="Displayed relationships" value={data.displayed_edges} />
            </div>
            <Panel title="Scientific relationship explorer"
                   subtitle="Select nodes to inspect their connections. Bounded graph sample.">
              <GraphView graph={data} />
            </Panel>
          </>
        )}
      </DataView>
    </>
  );
}

export function EvidenceVerification() {
  const [claim, setClaim] = useState(
    "Retrieval augmented generation can improve factual accuracy."
  );
  const [result, setResult] = useState<Data | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");

  async function run() {
    setBusy(true);
    setError("");
    setResult(null);

    try {
      setResult(await api("verify", { claim }));
    } catch (error) {
      setError((error as Error).message);
    } finally {
      setBusy(false);
    }
  }

  return (
    <>
      <Panel title="Scientific claim assessment"
             subtitle="Abstract-level natural language inference">
        <form onSubmit={event => {
          event.preventDefault();
          void run();
        }}>
          <textarea aria-label="Scientific claim"
            value={claim}
            maxLength={2000}
            onChange={event => setClaim(event.target.value)}
          />
          <button className="primary"
            disabled={busy || !claim.trim()}>
            <ShieldCheck size={17} /> Verify claim
          </button>
        </form>
        <p className="notice">
          Model scores estimate textual evidence relationships.
          They do not establish scientific truth.
        </p>
      </Panel>

      {busy && <Loading />}
      {error && <ErrorBox message={error} />}

      {result && (() => {
        const summary = result.summary || {};

        return (
          <>
            <Panel title="Evidence assessment">
              <h3 className="verdict">
                {String(summary.verdict || "Assessment completed")
                  .replaceAll("_", " ")}
              </h3>
              <div className="kpi-grid">
                <KPI label="Supporting sources"
                  value={summary.supporting_sources}
                  color={COLORS[2]} />
                <KPI label="Contradicting sources"
                  value={summary.contradicting_sources}
                  color="#fb7185" />
                <KPI label="Uncertain sources"
                  value={summary.uncertain_sources}
                  color={COLORS[3]} />
                <KPI label="Unique sources"
                  value={summary.unique_sources} />
              </div>
            </Panel>

            <Panel title="Evidence probabilities">
              <Chart data={(result.evidence || []).map((item: Data) => ({
                name: item.citation_id,
                entailment: item.probabilities?.entailment,
                contradiction: item.probabilities?.contradiction,
                neutral: item.probabilities?.neutral
              }))}
              keys={["entailment", "contradiction", "neutral"]} />
            </Panel>

            <Panel title="Source-level assessments">
              {(result.evidence || []).map((item: Data) => (
                <div key={item.paper_id}>
                  <div className="assessment">
                    <strong>{item.classification}</strong>
                    <span>Model score: {fmt(item.model_score, 4)}</span>
                    <span>Entropy: {fmt(item.uncertainty_entropy, 4)}</span>
                  </div>
                  <PaperCard paper={item} />
                </div>
              ))}
            </Panel>
          </>
        );
      })()}
    </>
  );
}

export function ScientificCorpus() {
  const [page, setPage] = useState(1);
  const [query, setQuery] = useState("");
  const [submitted, setSubmitted] = useState("");
  const [topic, setTopic] = useState("");

  const endpoint = `papers?page=${page}&page_size=10&query=${encodeURIComponent(submitted)}&topic=${encodeURIComponent(topic)}`;

  return (
    <>
      <DataView endpoint="corpus">
        {data => (
          <div className="kpi-grid">
            <KPI label="Scientific papers" value={data.paper_count} />
            <KPI label="Document chunks" value={data.embeddings?.document_chunks} />
            <KPI label="Embedding dimensions" value={data.embeddings?.embedding_dimensions} />
            <KPI label="Unique authors" value={data.ingestion?.unique_authors} />
          </div>
        )}
      </DataView>

      <Panel title="Scientific paper library">
        <form className="form-row"
          onSubmit={event => {
            event.preventDefault();
            setPage(1);
            setSubmitted(query);
          }}>
          <input aria-label="Filter papers"
            value={query}
            maxLength={200}
            placeholder="Search title or abstract"
            onChange={event => setQuery(event.target.value)} />
          <select aria-label="Scientific topic"
            value={topic}
            onChange={event => {
              setTopic(event.target.value);
              setPage(1);
            }}>
            <option value="">All topics</option>
            {["retrieval_augmented_generation",
              "large_language_models",
              "ai_agents",
              "knowledge_graphs",
              "evidence_verification"].map(value =>
                <option key={value} value={value}>
                  {value.replaceAll("_", " ")}
                </option>
              )}
          </select>
          <button className="primary">Filter</button>
        </form>
      </Panel>

      <DataView endpoint={endpoint}>
        {data => (
          <Panel title={`${data.total} matching papers`}>
            {(data.items || []).map((paper: Data) => (
              <PaperCard key={paper.paper_id} paper={paper} />
            ))}
            <div className="pagination">
              <button disabled={page <= 1}
                onClick={() => setPage(value => value - 1)}>
                Previous
              </button>
              <span>Page {page} of {Math.max(1, data.total_pages)}</span>
              <button disabled={page >= data.total_pages}
                onClick={() => setPage(value => value + 1)}>
                Next
              </button>
            </div>
          </Panel>
        )}
      </DataView>
    </>
  );
}

export function Evaluation() {
  return (
    <DataView endpoint="evaluation">
      {data => (
        <>
          <Panel title="Retrieval model comparison"
                 subtitle="Precision, recall, MRR and nDCG using topic-label proxies">
            <Chart
              data={comparisonRows(data.retrieval?.comparisons)}
              keys={["precision", "recall", "MRR", "nDCG"]}
            />
          </Panel>

          <Panel title="GraphRAG comparison">
            <Chart
              data={comparisonRows(data.graph_retrieval?.comparisons)}
              keys={["precision", "recall", "MRR", "nDCG"]}
            />
          </Panel>

          <div className="kpi-grid">
            <KPI label="NLI accuracy"
              value={data.verification?.accuracy} />
            <KPI label="NLI macro F1"
              value={data.verification?.macro_f1} />
            <KPI label="Controlled examples"
              value={data.verification?.controlled_examples} />
            <KPI label="Claims assessed"
              value={data.verification?.claims_assessed} />
          </div>

          <Panel title="Claim verdict distribution">
            <Chart
              data={Object.entries(
                data.verification?.verdict_distribution || {}
              ).map(([name, count]) => ({ name, count }))}
              keys={["count"]}
            />
          </Panel>

          <Panel title="Evaluation limitations">
            {(data.limitations || []).map((value: string) =>
              <p className="notice" key={value}>{value}</p>
            )}
          </Panel>
        </>
      )}
    </DataView>
  );
}

export function Observability() {
  return (
    <>
      <DataView endpoint="runtime">
        {data => (
          <div className="kpi-grid">
            <KPI label={PUBLIC_DEMO ? "Recorded process RSS (MB)" : "Current process RSS (MB)"}
              value={data.memory_rss_mb} />
            <KPI label={PUBLIC_DEMO ? "Recorded thread count" : "Current thread count"}
              value={data.thread_count} />
            <KPI label={PUBLIC_DEMO ? "Recorded API uptime (seconds)" : "API uptime (seconds)"}
              value={data.uptime_seconds} />
            <KPI label={PUBLIC_DEMO ? "Models ready at capture" : "Models ready"}
              value={data.models_ready ? "Yes" : "No"} />
          </div>
        )}
      </DataView>

      <DataView endpoint="monitoring">
        {data => (
          <>
            <div className="kpi-grid">
              <KPI label="Benchmark success rate"
                value={`${fmt(data.operational_monitoring?.success_rate_percent)}%`}
                color={COLORS[2]} />
              <KPI label="Benchmark traces" value={data.trace_events} />
              <KPI label="Controlled failures"
                value={data.controlled_failures_detected} />
              <KPI label="Observed RSS (MB)"
                value={data.maximum_observed_process_memory_mb} />
            </div>

            <Panel title="Operation latency"
                   subtitle="Historical controlled benchmark, milliseconds">
              <Chart data={Object.entries(
                data.performance_by_operation || {}
              ).map(([name, value]: [string, any]) => ({
                name: name.replaceAll("_", " "),
                median: value.latency?.median_ms,
                P95: value.latency?.p95_ms
              }))}
              keys={["median", "P95"]} />
            </Panel>
          </>
        )}
      </DataView>

      <DataView endpoint="traces">
        {data => (
          <Panel title="Execution traces"
                 subtitle="Stored benchmark events, not live request history">
            <div className="table-scroll">
              <table>
                <thead>
                  <tr>
                    <th>Operation</th>
                    <th>Status</th>
                    <th>Latency (ms)</th>
                    <th>CPU (ms)</th>
                    <th>RSS (MB)</th>
                  </tr>
                </thead>
                <tbody>
                  {(data.items || []).map((item: Data) => (
                    <tr key={item.trace_id}>
                      <td>{item.operation}</td>
                      <td className={item.status === "SUCCESS"
                        ? "success-text" : "warning-text"}>
                        {item.status}
                      </td>
                      <td>{fmt(item.duration_ms)}</td>
                      <td>{fmt(item.cpu_time_ms)}</td>
                      <td>{fmt(item.memory_after_mb)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </Panel>
        )}
      </DataView>
    </>
  );
}

export function MCPIntegration() {
  return (
    <DataView endpoint="mcp">
      {data => (
        <>
          <div className="kpi-grid">
            <KPI label="Tools executed" value={data.tools_executed} />
            <KPI label="Resources read" value={data.resources_read} />
            <KPI label="Prompts executed" value={data.prompts_executed} />
            <KPI label="Integration time (s)" value={data.total_seconds} />
          </div>

          <Panel title="MCP tool performance"
                 subtitle="Verified local stdio integration run">
            <Chart
              data={Object.entries(
                data.tool_execution_seconds || {}
              ).map(([name, seconds]) => ({
                name: name.replaceAll("_", " "),
                milliseconds: Number(seconds) * 1000
              }))}
              keys={["milliseconds"]}
            />
          </Panel>

          <Panel title="Protocol capabilities">
            <div className="status-grid">
              {(data.tool_names || []).map((name: string) => (
                <div key={name}>
                  <span>{name}</span>
                  <strong className="success-text">Verified</strong>
                </div>
              ))}
            </div>
            <p>Protocol: {data.protocol_version}</p>
            <p>Transport: {data.transport}</p>
            <p className="notice">
              Local MCP integration is verified. External AI
              assistant connectivity has not been tested.
            </p>
          </Panel>
        </>
      )}
    </DataView>
  );
}

export function SystemReports() {
  const [selected, setSelected] = useState("observability");

  return (
    <DataView endpoint="reports">
      {data => (
        <>
          <div className="status-grid">
            {Object.entries(data).map(([name, report]: [string, any]) => (
              <button className="report-card"
                key={name}
                onClick={() => setSelected(name)}>
                <strong>{name.replaceAll("_", " ")}</strong>
                <span className="success-text">{report.status}</span>
              </button>
            ))}
          </div>
          <Panel title={`${selected.replaceAll("_", " ")} report`}>
            <button onClick={() =>
              downloadJson(`${selected}.json`, data[selected])
            }>
              <Download size={16} /> Download report
            </button>
            <JsonView data={data[selected]} />
          </Panel>
        </>
      )}
    </DataView>
  );
}
