import * as React from "react";
import { Link, NavLink, Route, Routes } from "react-router";
import { ExternalLink, Moon, Sun } from "lucide-react";
import { IconButton, useColorScheme } from "strata-react";
import { loadSiteBundle } from "./data";
import { ArenaPage } from "./pages/ArenaPage";
import { DevelopPage } from "./pages/DevelopPage";
import { ExperimentsPage } from "./pages/ExperimentsPage";
import { GalleryPage } from "./pages/GalleryPage";
import { LearningPage } from "./pages/LearningPage";
import { OverviewPage } from "./pages/OverviewPage";
import { PerformancePage } from "./pages/PerformancePage";
import type { SiteBundle } from "./types";

const NAV_ITEMS = [
  { to: "/", label: "Overview", end: true },
  { to: "/gallery", label: "Gallery" },
  { to: "/learning", label: "Learning" },
  { to: "/arena", label: "Arena" },
  { to: "/develop", label: "Develop" },
  { to: "/performance", label: "Performance" },
  { to: "/experiments", label: "Experiments" },
];

export function App({ initialBundle }: { initialBundle?: SiteBundle }) {
  const { scheme, setPreference } = useColorScheme();
  const [bundle, setBundle] = React.useState<SiteBundle | null>(initialBundle ?? null);
  const [error, setError] = React.useState<string | null>(null);

  React.useEffect(() => {
    if (initialBundle) return;
    loadSiteBundle()
      .then(setBundle)
      .catch((e) => setError(String(e)));
  }, [initialBundle]);

  const navClass = ({ isActive }: { isActive: boolean }) =>
    `whitespace-nowrap rounded-control px-2.5 py-1.5 type-label transition-state ${
      isActive ? "bg-accent text-accent-foreground" : "text-muted-foreground hover:text-foreground"
    }`;

  return (
    <div className="min-h-screen bg-background text-foreground">
      <header className="sticky top-0 z-20 border-b border-border bg-card/95 backdrop-blur">
        <div className="mx-auto flex max-w-6xl flex-wrap items-center justify-between gap-3 px-4 py-2.5">
          <Link to="/" className="flex items-baseline gap-2">
            <span className="type-heading text-foreground">Strata Stills</span>
          </Link>

          <nav className="flex items-center gap-1 overflow-x-auto" aria-label="Main navigation">
            {NAV_ITEMS.map((item) => (
              <NavLink key={item.to} to={item.to} end={item.end} className={navClass}>
                {item.label}
              </NavLink>
            ))}
            <a
              href="https://github.com/jburnhams/strata-stills"
              target="_blank"
              rel="noreferrer"
              className="ml-1 inline-flex items-center gap-1 whitespace-nowrap rounded-control px-2.5 py-1.5 type-label text-muted-foreground transition-state hover:text-foreground"
            >
              GitHub
              <ExternalLink className="h-3 w-3" aria-hidden="true" />
            </a>
            <div className="ml-1">
              <IconButton
                size="sm"
                variant="ghost"
                icon={scheme === "dark" ? Sun : Moon}
                label={scheme === "dark" ? "Switch to light mode" : "Switch to dark mode"}
                onPress={() => setPreference(scheme === "dark" ? "light" : "dark")}
              />
            </div>
          </nav>
        </div>
      </header>

      <main className="mx-auto max-w-6xl px-4 py-8">
        {error ? (
          <div className="rounded-surface border border-danger/40 bg-danger-subtle p-6 type-body-sm text-danger">
            Failed to load public snapshot data: {error}
          </div>
        ) : !bundle ? (
          <div className="py-16 text-center type-body-sm text-muted-foreground">Loading public evidence snapshot…</div>
        ) : (
          <Routes>
            <Route path="/" element={<OverviewPage bundle={bundle} />} />
            <Route path="/gallery" element={<GalleryPage bundle={bundle} />} />
            <Route path="/learning" element={<LearningPage bundle={bundle} />} />
            <Route path="/arena" element={<ArenaPage bundle={bundle} />} />
            <Route path="/develop" element={<DevelopPage bundle={bundle} />} />
            <Route path="/performance" element={<PerformancePage bundle={bundle} />} />
            <Route path="/experiments" element={<ExperimentsPage bundle={bundle} />} />
          </Routes>
        )}
      </main>
    </div>
  );
}
