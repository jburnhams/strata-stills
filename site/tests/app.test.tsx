import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router";
import { ThemeProvider } from "strata-react";
import { App } from "../src/App";
import type { SiteBundle } from "../src/types";

const RELEASE_DIR = path.resolve(import.meta.dirname, "../../publication/releases/latest");

function loadRealBundle(): SiteBundle {
  const read = (rel: string) => JSON.parse(fs.readFileSync(path.join(RELEASE_DIR, rel), "utf-8"));
  const manifest = read("manifest.json");
  return {
    manifest,
    gallery: read(manifest.data.gallery),
    learning: read(manifest.data.learning),
    arena: read(manifest.data.arena),
    develop: read(manifest.data.develop),
    performance: read(manifest.data.performance),
    experiments: read(manifest.data.experiments),
  };
}

const BUNDLE = loadRealBundle();

function renderAt(route: string) {
  return render(
    <ThemeProvider>
      <MemoryRouter initialEntries={[route]}>
        <App initialBundle={BUNDLE} />
      </MemoryRouter>
    </ThemeProvider>,
  );
}

describe("strata-stills public site", () => {
  it("renders the overview with hero comparison, snapshot counts, and three findings", () => {
    renderAt("/");
    expect(screen.getByRole("heading", { name: /RAW photo development and learning my Lightroom edits/i })).toBeInTheDocument();
    expect(screen.getByText("21,367")).toBeInTheDocument();
    expect(screen.getByText("1,010")).toBeInTheDocument();
    expect(screen.getByText(/Three substantial findings/i)).toBeInTheDocument();
  });

  it("renders the gallery and filters to failures & non-improvements", async () => {
    const user = userEvent.setup();
    renderAt("/gallery");
    expect(screen.getByRole("heading", { name: "Gallery" })).toBeInTheDocument();

    await user.click(screen.getByRole("radio", { name: "Failures & non-improvements" }));
    expect(screen.getAllByText("Ornate glazed dome ceiling").length).toBeGreaterThan(0);
    expect(screen.getAllByText("Candlelit stone basin").length).toBeGreaterThan(0);
    expect(screen.getAllByText("Grey heron beside reeds").length).toBeGreaterThan(0);
  });

  it("renders learning, arena, develop, performance, and experiments routes cleanly", () => {
    for (const [route, heading] of [
      ["/learning", /Learning the look/i],
      ["/arena", /Preference evaluation/i],
      ["/develop", /RAW development/i],
      ["/performance", /Performance/i],
      ["/experiments", /Experiments and decisions/i],
    ] as const) {
      const { unmount } = renderAt(route);
      expect(screen.getByRole("heading", { level: 1, name: heading })).toBeInTheDocument();
      unmount();
    }
  });
});
