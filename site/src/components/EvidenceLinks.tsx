import { ExternalLink } from "lucide-react";
import type { EvidenceRecord } from "../types";

export function EvidenceLinks({
  refs,
  evidence,
  className = "",
}: {
  refs: readonly string[];
  evidence: readonly EvidenceRecord[];
  className?: string;
}) {
  const byId = new Map(evidence.map((e) => [e.id, e]));
  const items = refs.map((id) => byId.get(id)).filter((e): e is EvidenceRecord => Boolean(e));
  if (items.length === 0) return null;

  return (
    <span className={`inline-flex flex-wrap items-center gap-1.5 ${className}`}>
      {items.map((item) => (
        <a
          key={item.id}
          href={item.url}
          target="_blank"
          rel="noreferrer"
          title={`${item.title} — ${item.source} (${item.locator})`}
          className="inline-flex items-center gap-1 rounded-control border border-border bg-surface-sunken px-1.5 py-0.5 font-mono type-caption text-muted-foreground transition-state hover:border-primary/50 hover:text-foreground"
        >
          <span>{item.id}</span>
          <ExternalLink className="h-2.5 w-2.5" aria-hidden="true" />
        </a>
      ))}
    </span>
  );
}
