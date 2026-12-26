// "Which would you use?": one question a picture, either the best crop of one shape (or none) or which of the shapes' best, or the frame as taken, is preferred;
// "Other shapes" asks all of them of the picture at hand. Each proposal
// carries its own levelling angle, which can be nudged before it is taken. Built for a phone like the arena: one tap answers, and the answer can be taken back.
// The proposals are shown in an order that says nothing about how they were ranked (the server's doing), and why one was proposed is hidden until asked for.
import { useEffect, useRef, useState } from 'react'
import { Link } from 'react-router'
import { useQueryClient } from '@tanstack/react-query'
import { Alert, Button, ColorSchemeChoice, DataView, EmptyState, HttpError, KeysLegend, PageHeader, Skeleton, useHotkeys, useLoad, type Shortcut } from 'strata-react'
import { api, cropsImageUrl, type CropBox, type CropChoice, type CropProposal, type CropsState } from '../api'
import { fitBox } from '../cropGeometry'
import { href } from '../route'

const KEY = ['crops']
type Item = NonNullable<CropsState['item']>

/** The part `box` of a picture of width x height turned by `angle`, drawn from the one file the whole frame comes from. */
export function Crop({ src, width, height, box, angle = 0, label }: { src: string; width: number; height: number; box: CropBox; angle?: number; label: string }) {
  const [l, t, r, b] = box
  return (
    <svg viewBox={`${l * width} ${t * height} ${(r - l) * width} ${(b - t) * height}`} className="h-auto max-h-96 w-full" role="img" aria-label={label}>
      <image href={src} width={width} height={height} transform={`rotate(${-angle} ${width / 2} ${height / 2})`} />
    </svg>
  )
}

const turned = (angle: number) => (Math.abs(angle) < 0.05 ? 'not turned' : `turned ${Math.abs(angle).toFixed(1)}° ${angle > 0 ? 'anticlockwise' : 'clockwise'}`)

/** One proposal looked at closely: a slider for its angle, with the box shrunk as far as the turn needs. */
function Adjust({ item, proposal, onUse, onClose }: { item: Item; proposal: CropProposal; onUse: (angle: number, box: CropBox) => void; onClose: () => void }) {
  const [angle, setAngle] = useState(proposal.angle)
  const box = fitBox(proposal.box, angle, item.width, item.height)
  return (
    <section aria-label="Adjust the angle" className="grid gap-2">
      <Crop src={cropsImageUrl(item.id)} width={item.width} height={item.height} box={box} angle={angle} label="The crop being adjusted" />
      <label className="grid gap-1 type-body-sm">
        <span>Angle: {turned(angle)}</span>
        <input type="range" min={-10} max={10} step={0.1} value={angle} onChange={e => setAngle(Number(e.target.value))} className="w-full" />
      </label>
      <div className="flex flex-wrap gap-2">
        <Button onPress={() => onUse(Math.round(angle * 100) / 100, box)}>Use this</Button>
        <Button variant="ghost" onPress={() => setAngle(0)}>No turn</Button>
        <Button variant="ghost" onPress={() => setAngle(proposal.angle)}>Reset</Button>
        <Button variant="ghost" onPress={onClose}>Back</Button>
      </div>
    </section>
  )
}

export default function CropsPage() {
  const client = useQueryClient()
  const state = useLoad({ queryKey: KEY, queryFn: api.cropsNext, staleTime: Infinity, retry: false })
  const s = state.status === 'ready' ? state.data : null
  const item = s?.item ?? null
  const shape = item?.ratios.find(r => !r.answer) ?? null
  const winners = item && !shape ? item.ratios.filter(r => r.answer?.choice === 'box') : []
  const [failure, setFailure] = useState<string | null>(null)
  const [adjusting, setAdjusting] = useState<number | null>(null)
  const [reasons, setReasons] = useState(false)
  const busy = useRef(false), t0 = useRef(Date.now())
  const step = `${item?.id ?? ''}|${item?.ask ?? ''}|${shape?.name ?? ''}`
  useEffect(() => { t0.current = Date.now(); setAdjusting(null) }, [step])

  const act = async (f: () => Promise<CropsState>) => {
    if (busy.current) return
    busy.current = true; setFailure(null)
    try { client.setQueryData(KEY, await f()) }
    catch (e) { setFailure(e instanceof HttpError && e.reason ? e.reason : e instanceof Error ? e.message : String(e)); void client.invalidateQueries({ queryKey: KEY }) }
    finally { busy.current = false }
  }
  const send = (choice: CropChoice, more: { ratio?: string; angle?: number; box?: CropBox } = {}) => {
    if (s?.round && item) void act(() => api.cropsPick({ round: s.round!, id: item.id, choice, ms: Date.now() - t0.current, ...more }))
  }
  const take = (i: number) => {
    const p = shape?.proposals[i]
    if (shape && p) send(i, { ratio: shape.name, angle: p.angle, box: p.box })
    else if (winners[i]) send(winners[i].name)
  }
  const none = () => { if (shape) send('none', { ratio: shape.name }) }
  const undo = () => void act(api.cropsUndo)
  const more = () => send('more')
  const count = shape ? shape.proposals.length : winners.length

  const shortcuts: Shortcut[] = [
    ...[0, 1, 2, 3, 4].map(i => ({ keys: [String(i + 1)], label: `Crop ${i + 1}`, run: () => take(i), disabled: !item || i >= count })),
    { keys: ['0'], label: 'Leave as is', run: () => send('leave'), disabled: !item || !!shape },
    { keys: ['n'], label: 'None of this shape', run: none, disabled: !shape },
    { keys: ['s'], label: 'Skip the picture', run: () => send('skip'), disabled: !item },
    { keys: ['z'], label: 'Undo', run: undo, disabled: !s?.undo },
    { keys: ['o'], label: 'Other shapes', run: more, disabled: !item || item.ask === 'full' },
  ]
  useHotkeys(shortcuts)

  const src = item ? cropsImageUrl(item.id) : ''
  return (
    <main className="mx-auto grid max-w-screen-2xl gap-4 px-4 py-4">
      <PageHeader title="Which would you use?" scope={s?.round ? `${s.done} of ${s.total} pictures done` : undefined} actions={<>
        <Link to={href.projects()} className="type-body-sm">Projects</Link>
        <ColorSchemeChoice compact />
      </>} />
      <DataView state={state} isEmpty={x => !x.item} skeleton={<Skeleton className="aspect-3/1 w-full" />}
        empty={<EmptyState title={s?.round ? 'All answered' : 'No round yet'}>{s?.round ? 'Every picture of this round has an answer.' : 'Make one with scripts/crop_round.py.'}</EmptyState>}>
        {() => item && (
          <div className="grid gap-3">
            <h2 className="type-title-sm">{shape ? `The best ${shape.name === 'original' ? "crop in the camera's shape" : shape.name + ' crop'}?` : item.ask === 'compare' ? 'Which of these do you prefer?' : 'And which of these do you prefer?'}</h2>
            {shape && adjusting !== null && shape.proposals[adjusting]
              ? <Adjust key={`${step}|${adjusting}`} item={item} proposal={shape.proposals[adjusting]} onClose={() => setAdjusting(null)}
                  onUse={(angle, box) => send(adjusting, { ratio: shape.name, angle, box })} />
              : (
                <div className="grid grid-cols-2 items-start gap-3 lg:grid-cols-3">
                  <figure className="grid gap-1">
                    {shape
                      ? <Crop src={src} width={item.width} height={item.height} box={[0, 0, 1, 1]} label="The frame as taken" />
                      : <button type="button" onClick={() => send('leave')}><Crop src={src} width={item.width} height={item.height} box={[0, 0, 1, 1]} label="The frame as taken" /></button>}
                    <figcaption className="type-body-sm text-muted-foreground">{shape ? 'As taken (for reference)' : 'As taken (leave it)'}</figcaption>
                  </figure>
                  {shape && shape.proposals.map((p, i) => (
                    <figure key={`${step}|${i}`} className="grid gap-1">
                      <button type="button" onClick={() => take(i)}>
                        <Crop src={src} width={item.width} height={item.height} box={p.box} angle={p.angle} label={`Proposed crop ${i + 1}`} />
                      </button>
                      <figcaption className="flex flex-wrap items-center justify-between gap-2 type-body-sm text-muted-foreground">
                        <span>{i + 1}: {turned(p.angle)}</span>
                        <Button variant="ghost" size="sm" aria-label={`Adjust crop ${i + 1}`} onPress={() => setAdjusting(i)}>Adjust</Button>
                        {reasons && <span className="w-full">{p.why.join(', ') || 'no one rule stands out'}</span>}
                      </figcaption>
                    </figure>
                  ))}
                  {winners.map((r, i) => (
                    <figure key={`${step}|${r.name}`} className="grid gap-1">
                      <button type="button" onClick={() => take(i)}>
                        <Crop src={src} width={item.width} height={item.height} box={r.answer!.box!} angle={r.answer!.angle} label={item.ask === 'compare' ? `The ${r.name} crop` : `Your ${r.name} crop`} />
                      </button>
                      <figcaption className="type-body-sm text-muted-foreground">{i + 1}: {r.name}, {turned(r.answer!.angle!)}</figcaption>
                    </figure>
                  ))}
                </div>
              )}
            <div role="group" aria-label="Other answers" className="sticky bottom-0 flex flex-wrap gap-2 bg-background py-2">
              {shape
                ? <Button onPress={none}>None of these</Button>
                : <Button onPress={() => send('leave')}>Leave as is</Button>}
              {item.ask !== 'full' && <Button variant="ghost" onPress={more}>Other shapes</Button>}
              <Button variant="ghost" onPress={() => send('skip')}>Skip the picture</Button>
              <Button variant="ghost" onPress={undo}>Undo</Button>
              {shape && <Button variant="ghost" aria-pressed={reasons} onPress={() => setReasons(v => !v)}>{reasons ? 'Hide why' : 'Show why'}</Button>}
            </div>
          </div>
        )}
      </DataView>
      {s?.round && !item && s.done > 0 && <Button variant="ghost" onPress={undo}>Undo</Button>}
      {failure && <Alert tone="danger" announce>{failure}</Alert>}
      <KeysLegend shortcuts={shortcuts} />
    </main>
  )
}
