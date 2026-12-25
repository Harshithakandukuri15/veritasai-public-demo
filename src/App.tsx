import { useEffect, useState } from "react";

import {
  LayoutDashboard,
  BrainCircuit,
  Search,
  Network,
  ShieldCheck,
  LibraryBig,
  ChartNoAxesCombined,
  Activity,
  Plug,
  FileJson,
  Menu,
  Moon,
  Sun,
  PanelLeftClose,
  X
} from "lucide-react";

import { useApi } from "./components";
import { PUBLIC_DEMO } from "./demo";

import {
  Overview,
  ResearchStudio,
  ScientificSearch,
  KnowledgeGraph,
  EvidenceVerification,
  ScientificCorpus,
  Evaluation,
  Observability,
  MCPIntegration,
  SystemReports
} from "./pages";

const modules = [
  {
    name: "Overview",
    icon: LayoutDashboard,
    component: Overview,
    description: "Unified scientific research intelligence."
  },
  {
    name: "Research Studio",
    icon: BrainCircuit,
    component: ResearchStudio,
    description: "Investigate scientific questions with traceable evidence."
  },
  {
    name: "Scientific Search",
    icon: Search,
    component: ScientificSearch,
    description: "Explore scientific literature across four retrieval modes."
  },
  {
    name: "Knowledge Graph",
    icon: Network,
    component: KnowledgeGraph,
    description: "Discover relationships across scientific knowledge."
  },
  {
    name: "Evidence Verification",
    icon: ShieldCheck,
    component: EvidenceVerification,
    description: "Assess scientific claims and model uncertainty."
  },
  {
    name: "Scientific Corpus",
    icon: LibraryBig,
    component: ScientificCorpus,
    description: "Explore the indexed scientific paper collection."
  },
  {
    name: "AI Evaluation",
    icon: ChartNoAxesCombined,
    component: Evaluation,
    description: "Inspect controlled AI evaluation measurements."
  },
  {
    name: "Observability",
    icon: Activity,
    component: Observability,
    description: "Monitor performance, resource usage and execution traces."
  },
  {
    name: "MCP Integration",
    icon: Plug,
    component: MCPIntegration,
    description: "Explore verified Model Context Protocol capabilities."
  },
  {
    name: "System Reports",
    icon: FileJson,
    component: SystemReports,
    description: "Inspect and export engineering execution reports."
  }
];

export default function App() {
  const [active, setActive] = useState(0);
  const [collapsed, setCollapsed] = useState(false);
  const [mobile, setMobile] = useState(false);
  const [theme, setTheme] = useState(
    localStorage.getItem("veritasai-theme") || "dark"
  );
  const [palette, setPalette] = useState(false);
  const [search, setSearch] = useState("");

  const health = useApi("health");

  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    localStorage.setItem("veritasai-theme", theme);
  }, [theme]);

  useEffect(() => {
    const handler = (event: KeyboardEvent) => {
      if ((event.ctrlKey || event.metaKey) &&
          event.key.toLowerCase() === "k") {
        event.preventDefault();
        setPalette(value => !value);
      }

      if (event.key === "Escape") {
        setPalette(false);
        setMobile(false);
      }
    };

    window.addEventListener("keydown", handler);
    return () => window.removeEventListener("keydown", handler);
  }, []);

  useEffect(() => {
    const timer = window.setInterval(health.refresh, 30000);
    return () => window.clearInterval(timer);
  }, []);

  function navigate(index: number) {
    setActive(index);
    setMobile(false);
    setPalette(false);
    setSearch("");
    window.scrollTo(0, 0);
  }

  const current = modules[active];
  const Page = current.component;

  return (
    <div className={`app ${collapsed ? "collapsed" : ""}`}>
      {mobile && <div className="mobile-overlay"
        onClick={() => setMobile(false)} />}

      <aside className={`sidebar ${mobile ? "mobile-open" : ""}`}>
        <div className="brand">
          <div className="brand-icon"><BrainCircuit size={25} /></div>
          <div className="brand-text">
            <strong>VeritasAI</strong>
            <small>RESEARCH INTELLIGENCE</small>
          </div>
        </div>

        <div className="nav-caption">WORKSPACE</div>

        <nav aria-label="Dashboard navigation">
          {modules.map((module, index) => {
            const Icon = module.icon;

            return (
              <button
                key={module.name}
                title={module.name}
                aria-label={module.name}
                aria-current={active === index ? "page" : undefined}
                className={`nav-item ${active === index ? "active" : ""}`}
                onClick={() => navigate(index)}>
                <Icon size={19} />
                <span>{module.name}</span>
              </button>
            );
          })}
        </nav>

        <div className="sidebar-bottom">
          <span className="connection-dot" />
          <div className="brand-text">
            <strong>{PUBLIC_DEMO ? "Public demo" : "Local workspace"}</strong>
            <small>VeritasAI v0.11.0</small>
          </div>
        </div>
      </aside>

      <main>
        <header className="topbar">
          <button className="icon-button desktop-toggle"
            aria-label="Toggle sidebar"
            onClick={() => setCollapsed(value => !value)}>
            <PanelLeftClose size={19} />
          </button>

          <button className="icon-button mobile-toggle"
            aria-label="Open navigation"
            onClick={() => setMobile(true)}>
            <Menu size={20} />
          </button>

          <span className="breadcrumb">
            Workspace / {current.name}
          </span>

          <div className="header-actions">
            <button className="search-trigger"
              onClick={() => setPalette(true)}>
              <Search size={16} />
              <span>Search modules</span>
              <kbd>Ctrl K</kbd>
            </button>

            <button className="icon-button"
              aria-label="Toggle theme"
              onClick={() =>
                setTheme(value => value === "dark" ? "light" : "dark")
              }>
              {theme === "dark" ? <Sun size={18} /> : <Moon size={18} />}
            </button>

            <span className={`health-pill ${
              health.data?.status === "READY" && !health.error
                ? "online" : "offline"
            }`}>
              <i />
              {PUBLIC_DEMO ? "Recorded demo" : health.loading ? "Checking" :
                health.data?.status === "READY" && !health.error
                  ? "System online" : "API unavailable"}
            </span>
          </div>
        </header>

        <div className="content">
          {PUBLIC_DEMO && (
            <div className="demo-banner" role="note">
              <strong>PUBLIC DEMONSTRATION</strong>
              <p>
                Explore verified results recorded from the local
                VeritasAI engine. No live AI inference is running.
                Scientific text is omitted from this public edition. Use the default examples to explore recorded results.
              </p>
            </div>
          )}
          <div className="page-heading">
            <div className="eyebrow">VERITASAI / INTELLIGENCE PLATFORM</div>
            <h1>{current.name}</h1>
            <p>{current.description}</p>
          </div>

          <Page key={current.name} />

          <footer>
            VeritasAI Research Intelligence
            <span>Scientific assessments are not truth guarantees.</span>
          </footer>
        </div>
      </main>

      {palette && (
        <div className="modal-backdrop"
             onClick={() => setPalette(false)}>
          <div className="command-palette"
               role="dialog"
               aria-label="Search dashboard modules"
               onClick={event => event.stopPropagation()}>
            <div className="form-row">
              <input autoFocus
                aria-label="Find module"
                placeholder="Find a dashboard module..."
                value={search}
                onChange={event => setSearch(event.target.value)} />
              <button aria-label="Close search"
                onClick={() => setPalette(false)}>
                <X size={18} />
              </button>
            </div>

            {modules.map((module, index) => (
              module.name.toLowerCase().includes(search.toLowerCase()) &&
              <button className="palette-item"
                key={module.name}
                onClick={() => navigate(index)}>
                <module.icon size={18} /> {module.name}
              </button>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}
