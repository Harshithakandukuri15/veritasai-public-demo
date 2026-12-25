import type { Data } from "./api";

export const PUBLIC_DEMO =
  import.meta.env.VITE_PUBLIC_DEMO === "true";

async function snapshot(name: string) {
  const response = await fetch(
    `/demo/${name}.json`
  );

  if (!response.ok) {
    throw new Error("Recorded demo data unavailable.");
  }

  return await response.json();
}

function normalized(value: unknown) {
  return String(value ?? "").trim().toLowerCase();
}

function requireMatch(actual: unknown, expected: unknown) {
  if (normalized(actual) !== normalized(expected)) {
    throw new Error(
      "Public demo supports the recorded example only. " +
      "Use the local application for new research."
    );
  }
}

export async function demoApi(
  endpoint: string,
  payload?: Data
): Promise<any> {
  const url = new URL(
    endpoint,
    "https://demo.invalid/"
  );

  const name = url.pathname.slice(1);

  if (name === "health") {
    return {
      status: "DEMO",
      project: "VeritasAI",
      models_ready: false,
      live_inference: false
    };
  }

  if (name === "papers") {
    const corpus = await snapshot("papers");

    const query = normalized(
      url.searchParams.get("query")
    );

    const topic = url.searchParams.get("topic") || "";

    const page = Math.max(
      1,
      Number(url.searchParams.get("page") || 1)
    );

    const size = Math.min(
      100,
      Math.max(
        1,
        Number(url.searchParams.get("page_size") || 20)
      )
    );

    const records = corpus.items.filter((paper: Data) => {
      const topicMatch =
        !topic || (paper.topics || []).includes(topic);

      const textMatch =
        !query ||
        normalized(paper.title).includes(query) ||
        normalized(paper.abstract).includes(query);

      return topicMatch && textMatch;
    });

    return {
      page,
      page_size: size,
      total: records.length,
      total_pages: Math.ceil(records.length / size),
      items: records.slice(
        (page - 1) * size,
        page * size
      )
    };
  }

  if (name === "graph") {
    const limit = Number(
      url.searchParams.get("limit") || 100
    );

    if (![30, 50, 100, 150].includes(limit)) {
      throw new Error("Unsupported graph sample size.");
    }

    return snapshot(`graph-${limit}`);
  }

  if (name === "research" || name === "verify") {
    const recorded = await snapshot(name);

    const field = name === "research"
      ? "question" : "claim";

    requireMatch(
      payload?.[field],
      recorded.request[field]
    );

    return recorded.result;
  }

  if (name === "search") {
    const mode = payload?.mode || "hybrid";
    const topK = Number(payload?.top_k || 5);

    if (
      !["keyword", "semantic", "hybrid", "graphrag"].includes(mode) ||
      ![3, 5, 10].includes(topK)
    ) {
      throw new Error("Unsupported recorded search.");
    }

    const recorded = await snapshot(
      `search-${mode}-${topK}`
    );

    requireMatch(
      payload?.query,
      recorded.request.query
    );

    return recorded.result;
  }

  if (name.startsWith("reports/")) {
    const reports = await snapshot("reports");
    const reportName = name.split("/")[1];

    if (!Object.hasOwn(reports, reportName)) {
      throw new Error("Unknown report.");
    }

    return reports[reportName];
  }

  const allowed = [
    "overview",
    "corpus",
    "evaluation",
    "monitoring",
    "traces",
    "mcp",
    "reports",
    "runtime"
  ];

  if (!allowed.includes(name)) {
    throw new Error("Unsupported demo endpoint.");
  }

  return snapshot(name);
}
