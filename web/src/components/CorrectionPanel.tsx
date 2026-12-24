// One question: "What is still wrong with this picture's brightness or colour?" Three sliders over the automatic look, shown at once on the picture above (correction.ts), then made
// at full quality as a new variant with everything else as it was. A correction that is right is copied to the pictures it also fits: they are chosen by hand, nearest in the folder
// first, because the same correction laid over a whole shoot made it worse (docs/progress.md 2026-12-24).
import { useMemo } from 'react'
import { useQueryClient } from '@tanstack/react-query'
import { AsyncButton, Button, Disclosure, Field, SelectableGrid, Slider, Thumbnail, format, toast, useAsyncAction, useSelection } from 'strata-react'
import { api, imageUrl, itemThumbUrl, type Item, type Stage, type Variant } from '../api'
import { LIMITS, NONE, correctionOf, sameCorrection, withCorrection, type Correction } from '../correction'
import { href } from '../route'

const SLIDERS: { key: keyof Correction; label: string; hint: string }[] = [
  { key: 'brightness', label: 'Brightness', hint: 'Stops: +1 is twice the light.' },
  { key: 'warmth', label: 'Warmth', hint: 'Up is warmer, down is cooler.' },
  { key: 'tint', label: 'Tint', hint: 'Up is more magenta, down is greener.' },
]

/** The other pictures of the folder, the nearest to this one first. */
export function nearestFirst(items: Item[], id: string): Item[] {
  const at = items.findIndex(i => i.id === id)
  return items.map((i, n) => ({ i, d: Math.abs(n - at) })).filter(x => x.i.id !== id).sort((a, b) => a.d - b.d).map(x => x.i)
}

function CopyCorrection({ project, item, variant, others }: { project: string; item: string; variant: string; others: Item[] }) {
  const chosen = useSelection(others, i => i.id)
  const copy = useAsyncAction(async () => {
    const r = await api.copyCorrection(project, item, variant, [...chosen.selected])
    toast.show({
      title: r.queued ? `Making ${format.count(r.queued, 'picture')} with this correction` : 'These pictures already have this correction',
      description: r.queued && r.existing ? `${format.count(r.existing, 'picture')} already had it.` : undefined,
      action: r.queued ? { label: 'Show jobs', onPress: () => { location.hash = '#' + href.jobs() } } : undefined,
    })
    chosen.clear()
  })
  return (
    <div className="grid gap-3 pt-3">
      <p className="type-body-sm text-muted-foreground">Choose pictures taken in the same light. Each is made again with all of this picture's settings, as a new variant.</p>
      <SelectableGrid<Item>
        label="Pictures to copy the correction to"
        rows={others}
        rowKey={i => i.id}
        renderImage={i => <Thumbnail src={i.primary ? [itemThumbUrl(project, i.id, i.primary), imageUrl(project, i.id, i.primary, 'original', 360)] : null} alt="" aspect="4/3" missing="No picture" className="size-full" />}
        detail={i => <span className="font-mono">{i.stem}</span>}
        selection={{ ...chosen, rowLabel: i => i.stem }}
        aspect="landscape"
        tileSize="sm"
      />
      <div>
        <AsyncButton disabled={chosen.count === 0} phase={copy.phase} error={copy.error} labels={{ idle: chosen.count ? `Copy to ${format.count(chosen.count, 'picture')}` : 'Copy to the chosen pictures', pending: 'Copying…', done: 'Copied', error: 'Try again' }} onPress={() => void copy.run()} />
      </div>
    </div>
  )
}

export interface CorrectionPanelProps {
  project: string; item: string; variant: Variant & { stages: Stage[] }; siblings: Item[]
  value: Correction; onChange: (c: Correction) => void; onShow: (variant: string) => void
}

export default function CorrectionPanel({ project, item, variant, siblings, value, onChange, onShow }: CorrectionPanelProps) {
  const client = useQueryClient()
  const made = correctionOf(variant.stages), changed = !sameCorrection(value, made)
  const others = useMemo(() => nearestFirst(siblings, item), [siblings, item])
  const save = useAsyncAction(async () => {
    const j = await api.generate(project, item, { variant: variant.source_variant, preset: variant.preset, stages: withCorrection(variant.stages, value) })
    if (j.state === 'exists') { onShow(j.variant); return }
    client.setQueryData(['generate', project, item], j) // the Generate panel follows the item's newest job, and shows what it made when it ends
  })
  return (
    <section aria-labelledby="correct" className="grid gap-3 rounded-surface border border-border p-4">
      <h2 id="correct" className="type-heading">Correct this picture</h2>
      <div className="grid gap-4 md:grid-cols-3">
        {SLIDERS.map(s => (
          <Field key={s.key} label={s.label} hint={s.hint}>
            <Slider value={value[s.key]} min={-LIMITS[s.key]} max={LIMITS[s.key]} step={0.05} onChange={v => onChange({ ...value, [s.key]: Math.round(v * 100) / 100 })} />
          </Field>
        ))}
      </div>
      <div className="flex flex-wrap items-center gap-3">
        <AsyncButton disabled={!changed} phase={save.phase} error={save.error} labels={{ idle: 'Make this picture', pending: 'Starting…', done: 'Started', error: 'Try again' }} onPress={() => void save.run()} />
        <Button variant="ghost" disabled={!changed} onPress={() => onChange(made)}>Undo changes</Button>
        <Button variant="ghost" disabled={sameCorrection(value, NONE)} onPress={() => onChange(NONE)}>No correction</Button>
        {changed && <p className="type-caption text-muted-foreground">Shown on the picture above; not made yet.</p>}
      </div>
      {!changed && !sameCorrection(made, NONE) && others.length > 0 && (
        <Disclosure summary="Copy this correction to other pictures"><CopyCorrection project={project} item={item} variant={variant.id} others={others} /></Disclosure>
      )}
    </section>
  )
}
