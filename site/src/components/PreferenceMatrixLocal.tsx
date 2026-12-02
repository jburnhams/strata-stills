// Mirrors `PreferenceMatrix` proposed in jburnhams/strata-react#470.
// Replace with `import { PreferenceMatrix } from "strata-react"` once that PR is released.
import * as React from "react";
import { cn, format } from "strata-react";

export type PreferenceCandidate = {
  id: string;
  label: string;
  note?: string;
  retired?: boolean;
};

export type PreferencePair = {
  a: string;
  b: string;
  aWins: number;
  bWins: number;
  ties?: number;
};

export type PreferenceSelection = {
  rowId: string;
  colId: string;
  rowLabel: string;
  colLabel: string;
  rowWins: number;
  colWins: number;
  ties: number;
  total: number;
};

type OrientedCell = {
  rowWins: number;
  colWins: number;
  ties: number;
  decisive: number;
  total: number;
};

function orientKey(rowId: string, colId: string): string {
  return `${rowId}\0${colId}`;
}

export function PreferenceMatrix({
  label,
  candidates,
  pairs,
  note,
  selectedPair,
  onSelectPair,
  showContrastBar = true,
  className,
}: {
  label: string;
  candidates: readonly PreferenceCandidate[];
  pairs: readonly PreferencePair[];
  note?: string;
  selectedPair?: readonly [string, string] | null;
  onSelectPair?: (selection: PreferenceSelection) => void;
  showContrastBar?: boolean;
  className?: string;
}) {
  const { lookup, totalVotes, defaultPair } = React.useMemo(() => {
    const map = new Map<string, OrientedCell>();
    const add = (r: string, c: string, rw: number, cw: number, t: number) => {
      const key = orientKey(r, c);
      const prev = map.get(key) ?? { rowWins: 0, colWins: 0, ties: 0, decisive: 0, total: 0 };
      const rowWins = prev.rowWins + rw;
      const colWins = prev.colWins + cw;
      const ties = prev.ties + t;
      map.set(key, { rowWins, colWins, ties, decisive: rowWins + colWins, total: rowWins + colWins + ties });
    };

    let sumVotes = 0;
    for (const p of pairs) {
      if (p.a === p.b) continue;
      const aw = Math.max(0, Number.isFinite(p.aWins) ? p.aWins : 0);
      const bw = Math.max(0, Number.isFinite(p.bWins) ? p.bWins : 0);
      const ti = Math.max(0, Number.isFinite(p.ties ?? 0) ? (p.ties ?? 0) : 0);
      if (aw + bw + ti === 0) continue;
      add(p.a, p.b, aw, bw, ti);
      add(p.b, p.a, bw, aw, ti);
      sumVotes += aw + bw + ti;
    }

    let best: readonly [string, string] | null = null;
    let bestTotal = 0;
    for (let i = 0; i < candidates.length; i++) {
      for (let j = i + 1; j < candidates.length; j++) {
        const cell = map.get(orientKey(candidates[i].id, candidates[j].id));
        if (cell && cell.total > bestTotal) {
          bestTotal = cell.total;
          best = [candidates[i].id, candidates[j].id];
        }
      }
    }

    return { lookup: map, totalVotes: sumVotes, defaultPair: best };
  }, [candidates, pairs]);

  const [internalPair, setInternalPair] = React.useState<readonly [string, string] | null>(null);
  const isControlled = selectedPair !== undefined;
  const activePair = isControlled ? selectedPair : (internalPair ?? defaultPair);
  const byId = React.useMemo(() => new Map(candidates.map((c) => [c.id, c])), [candidates]);

  const activeSelection = React.useMemo<PreferenceSelection | null>(() => {
    if (!activePair) return null;
    const [rowId, colId] = activePair;
    const row = byId.get(rowId);
    const col = byId.get(colId);
    const cell = lookup.get(orientKey(rowId, colId));
    if (!row || !col || !cell || cell.total === 0) return null;
    return {
      rowId,
      colId,
      rowLabel: row.label,
      colLabel: col.label,
      rowWins: cell.rowWins,
      colWins: cell.colWins,
      ties: cell.ties,
      total: cell.total,
    };
  }, [activePair, byId, lookup]);

  const cellStyle = (cell: OrientedCell | undefined): React.CSSProperties | undefined => {
    if (!cell || cell.decisive === 0) return undefined;
    const share = cell.rowWins / cell.decisive;
    const delta = Math.abs(share - 0.5);
    if (delta < 0.05) return undefined;
    const pct = Math.max(5, Math.min(22, Math.round(delta * 44)));
    const token = share > 0.5 ? "var(--primary)" : "var(--danger)";
    return { backgroundColor: `color-mix(in oklch, ${token} ${pct}%, transparent)` };
  };

  return (
    <figure className={cn("rounded-surface border border-border bg-card text-card-foreground", className)}>
      <figcaption className="flex flex-wrap items-baseline justify-between gap-2 border-b border-border px-4 py-2.5">
        <div className="min-w-0">
          <span className="type-label text-foreground">{label}</span>
          {note && <p className="mt-0.5 type-caption text-muted-foreground">{note}</p>}
        </div>
        <span className="font-mono type-caption tabular-nums text-muted-foreground">
          {totalVotes === 0 ? "No comparisons" : `${totalVotes.toLocaleString()} votes`}
        </span>
      </figcaption>

      <div className="overflow-x-auto">
        <table className="w-full border-collapse text-left">
          <caption className="sr-only">{label}</caption>
          <thead>
            <tr className="border-b border-border bg-surface-sunken type-caption text-muted-foreground">
              <th scope="col" className="px-3 py-2 font-medium">
                Row vs Column
              </th>
              {candidates.map((col) => (
                <th
                  key={col.id}
                  scope="col"
                  className={cn("px-2 py-2 text-right font-medium", col.retired ? "text-muted-foreground" : "text-foreground")}
                >
                  {col.label}
                </th>
              ))}
            </tr>
          </thead>
          <tbody className="divide-y divide-border">
            {candidates.map((row) => (
              <tr key={row.id}>
                <th scope="row" className="whitespace-nowrap px-3 py-2 text-left type-label font-medium text-foreground">
                  <span>{row.label}</span>
                  {row.retired && (
                    <span className="ml-1.5 rounded-control bg-surface-sunken px-1.5 py-0.5 type-caption font-normal text-muted-foreground">
                      retired
                    </span>
                  )}
                </th>
                {candidates.map((col) => {
                  if (row.id === col.id) {
                    return (
                      <td
                        key={col.id}
                        className="border-l border-border/60 bg-surface-sunken/60 px-2 py-2 text-right font-mono type-caption text-muted-foreground/50"
                      >
                        —
                      </td>
                    );
                  }
                  const cell = lookup.get(orientKey(row.id, col.id));
                  if (!cell || cell.total === 0) {
                    return (
                      <td
                        key={col.id}
                        className="border-l border-border/60 px-2 py-2 text-right font-mono type-caption text-muted-foreground/45"
                        aria-label={`${row.label} vs ${col.label}: no comparisons`}
                      >
                        —
                      </td>
                    );
                  }
                  const isSelected =
                    activePair !== null &&
                    ((activePair[0] === row.id && activePair[1] === col.id) ||
                      (activePair[0] === col.id && activePair[1] === row.id));
                  const isPrimary = activePair !== null && activePair[0] === row.id && activePair[1] === col.id;
                  const headline = cell.decisive > 0 ? format.share(cell.rowWins / cell.decisive) : "Tie";
                  const countText =
                    cell.ties > 0 ? `${cell.rowWins}–${cell.colWins} · ${cell.ties}t` : `${cell.rowWins}–${cell.colWins}`;

                  return (
                    <td
                      key={col.id}
                      style={cellStyle(cell)}
                      className={cn(
                        "border-l border-border/60 p-0 text-right align-middle",
                        isPrimary ? "ring-2 ring-inset ring-ring" : isSelected && "ring-1 ring-inset ring-ring/50",
                      )}
                    >
                      <button
                        type="button"
                        onClick={() => {
                          if (!isControlled) setInternalPair([row.id, col.id]);
                          onSelectPair?.({
                            rowId: row.id,
                            colId: col.id,
                            rowLabel: row.label,
                            colLabel: col.label,
                            rowWins: cell.rowWins,
                            colWins: cell.colWins,
                            ties: cell.ties,
                            total: cell.total,
                          });
                        }}
                        aria-pressed={isPrimary}
                        aria-label={`${row.label} vs ${col.label}: ${row.label} ${cell.rowWins}, ${col.label} ${cell.colWins}${cell.ties > 0 ? `, ${cell.ties} ties` : ""}`}
                        className="block h-full w-full cursor-pointer px-2 py-1.5 text-right transition-state hover:bg-accent/50 focus-visible:outline-2 focus-visible:-outline-offset-2 focus-visible:outline-ring"
                      >
                        <div className="flex flex-col items-end font-mono tabular-nums">
                          <span className="type-body-sm font-medium text-foreground">{headline}</span>
                          <span className="type-caption text-muted-foreground">{countText}</span>
                        </div>
                      </button>
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      {showContrastBar && activeSelection && (
        <div className="border-t border-border bg-surface-sunken/50 px-4 py-3">
          <div className="flex flex-wrap items-baseline justify-between gap-2 type-caption">
            <div className="flex items-baseline gap-2">
              <span className="type-label text-foreground">{activeSelection.rowLabel}</span>
              <span className="text-muted-foreground">vs</span>
              <span className="type-label text-foreground">{activeSelection.colLabel}</span>
            </div>
            <div className="font-mono tabular-nums text-muted-foreground">
              {activeSelection.rowWins}–{activeSelection.colWins}
              {activeSelection.ties > 0 ? ` (${activeSelection.ties} ties)` : ""} · n={activeSelection.total}
            </div>
          </div>
          <div
            className="mt-2 flex h-3 w-full overflow-hidden rounded-full bg-surface-sunken ring-1 ring-inset ring-border"
            role="img"
            aria-label={`${activeSelection.rowLabel} ${activeSelection.rowWins}, ties ${activeSelection.ties}, ${activeSelection.colLabel} ${activeSelection.colWins}`}
          >
            {activeSelection.rowWins > 0 && (
              <div style={{ width: `${(activeSelection.rowWins / activeSelection.total) * 100}%` }} className="h-full bg-primary" />
            )}
            {activeSelection.ties > 0 && (
              <div style={{ width: `${(activeSelection.ties / activeSelection.total) * 100}%` }} className="h-full bg-muted-foreground/40" />
            )}
            {activeSelection.colWins > 0 && (
              <div style={{ width: `${(activeSelection.colWins / activeSelection.total) * 100}%` }} className="h-full bg-foreground/25" />
            )}
          </div>
          <div className="mt-1.5 flex flex-wrap justify-between gap-2 font-mono type-caption tabular-nums text-muted-foreground">
            <span>
              {activeSelection.rowLabel}: {activeSelection.rowWins}
              {activeSelection.rowWins + activeSelection.colWins > 0
                ? ` (${format.share(activeSelection.rowWins / (activeSelection.rowWins + activeSelection.colWins))} decisive)`
                : ""}
            </span>
            {activeSelection.ties > 0 && <span>Ties: {activeSelection.ties}</span>}
            <span>
              {activeSelection.colLabel}: {activeSelection.colWins}
              {activeSelection.rowWins + activeSelection.colWins > 0
                ? ` (${format.share(activeSelection.colWins / (activeSelection.rowWins + activeSelection.colWins))} decisive)`
                : ""}
            </span>
          </div>
        </div>
      )}
    </figure>
  );
}
