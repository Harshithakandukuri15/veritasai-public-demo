# VeritasAI Research Intelligence

An interactive scientific research intelligence dashboard
for exploring scientific retrieval, knowledge graphs,
evidence verification and research engineering metrics.

## Live Demonstration

https://veritasai-research-intelligence.vercel.app

## Engineering Results

- 100 scientific papers processed locally
- 202 embedding vectors with 384 dimensions
- 6 specialized research workflow agents
- 6 Model Context Protocol tools
- 15 REST API endpoints in the local engine
- 10 interactive dashboard modules
- 328 Python tests passed
- 20 local application browser tests passed
- 15 public demonstration browser tests passed
- 15 remote production browser tests passed
- 27 remotely verified data snapshots
- 100% measured citation integrity
- 100% measured excerpt grounding
- Zero paid API calls

## System Architecture

```mermaid
flowchart LR
    A[arXiv Sources] --> B[Scientific Data Ingestion]
    B --> C[Embedding and Retrieval]
    C --> D[Knowledge Graph]
    D --> E[Research Workflow]
    E --> F[Evidence Verification]
    F --> G[FastAPI Backend]
    G --> H[Recorded Metadata Snapshots]
    H --> I[React Dashboard]
    I --> J[Vercel Public Demo]
```

## Dashboard Modules

1. Overview
2. Research Studio
3. Scientific Search
4. Knowledge Graph
5. Evidence Verification
6. Scientific Corpus
7. AI Evaluation
8. Observability
9. MCP Integration
10. System Reports

## Technology Stack

### Public Dashboard

- React
- TypeScript
- Vite
- Recharts
- Lucide React
- Playwright
- Vercel

### Local Research Engine

- Python
- FastAPI
- LangGraph
- Sentence Transformers
- NetworkX
- BM25
- Model Context Protocol
- Pytest

## Run the Public Dashboard

Install Node.js and execute:

```powershell
npm ci
$env:VITE_PUBLIC_DEMO = "true"
npm run dev
```

## Production Build

```powershell
npm run build
npm run preview
```

## Browser Tests

```powershell
npx playwright install chromium
npm run build
npx playwright test --config=playwright.demo.config.ts --reporter=list
```

## Public Demonstration Scope

This repository contains the recorded public dashboard
and the local research engine source code.

Scientific text is minimized. Paper metadata, source
links and recorded engineering metrics are retained.

The public demonstration does not perform live AI inference.
New questions outside recorded examples are not answered.

Citation integrity and excerpt grounding measurements
describe the original local engine, not scientific truth.

Scientific papers remain attributable to their original
authors and publishers through the provided source links.

## Author

Harshitha Kandukuri

Master's in Data Engineering and Artificial Intelligence

ESILV, Paris, France.

## Complete Research Engine Source

The engine directory contains the Python implementation
of scientific ingestion, embedding generation, hybrid
retrieval, knowledge graphs, research agents, evidence
verification, MCP integration and the FastAPI backend.

The repository root contains the verified React public
dashboard and recorded metadata snapshots.

Raw scientific datasets, generated vector indexes,
model caches and private execution outputs are excluded.

The local research engine requires its dependencies,
scientific data and generated indexes before execution.

The public dashboard operates independently of the
local engine and does not perform live AI inference.

