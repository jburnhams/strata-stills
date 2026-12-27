// "Which would you use?": one question a picture, either the best crop of one shape (or none) or which of the shapes' best, or the frame as taken, is preferred;
// "Other shapes" asks all of them of the picture at hand, "No real difference" says the choice is none. Each crop
// carries its own angle, on a slider always in view, with the level estimate (when there is a sure one) marked on it and snapped to. Built for a phone like the arena: one tap answers, and the answer can be taken back.
// The proposals are shown in an order that says nothing about how they were ranked (the server's doing), and why one was proposed is hidden until asked for.
import { useEffect, useRef, useState } from 'react'
import { Link } from 'react-router'
import { useQuery, useQueryClient } from '@tanstack/react-query'
import { Alert, Button, ColorSchemeChoice, DataView, EmptyState, HttpError, KeysLegend, PageHeader, Skeleton, useHotkeys, useLoad, type Shortcut } from 'strata-react'
import { api, cropsImageUrl, type CropBox, type CropChoice, type CropProposal, type CropsState } from '../api'
import { fitBox } from '../cropGeometry'
import { href } from '../route'

const KEY = ['crops']
type Item = NonNullable<CropsState['item']>

/** The part `box` of a picture of width x height turned by `angle`, drawn from the one file the whole frame comes from. */
export function Crop({ src, width, height, box, angle = 0, label }: { src: string; width: number; height: number; box: CropBox; angle?: number; label: string }) {
  const [l, t, r, b] = box
  const w = (r - l) * width, h = (b - t) * height
  // The element has the crop's own shape, also when its height is capped: an svg wider than its viewBox does not clip to it, and shows the picture (and
  // the blank corners of a turned one) on either side of the crop.
  return (
    <svg viewBox={`${l * width} ${t * height} ${w} ${h}`} className="mx-auto h-auto" style={{ width: `min(100%, ${(24 * w) / h}rem)`, aspectRatio: `${w} / ${h}` }} role="img" aria-label={label}>
      <image href={src} width={width} height={height} transform={`rotate(${-angle} ${width / 2} ${height / 2})`} />
    </svg>
  )
}

const turned = (angle: number) => (Math.abs(angle) < 0.05 ? 'not turned' : `turned ${Math.abs(angle).toFixed(1)}° ${angle > 0 ? 'anticlockwise' : 'clockwise'}`)

export const SNAP = 0.4 // degrees: this close to the level estimate, the slider takes it

/** The angle of one crop, always in view: a slider with the level estimate marked on it, which it snaps to. */
function Level({ name, angle, proposed, level, onChange }: { name: string; angle: number; proposed: number; level: number | null; onChange: (angle: number) => void }) {
  const set = (v: number) => onChange(level !== null && Math.abs(v - level) <= SNAP ? level : v)
  return (
    <div className="grid gap-1 type-body-sm">
      <input type="range" aria-label={`Angle of ${name}`} min={-10} max={10} step={0.1} value={angle} onChange={e => set(Number(e.target.value))} className="w-full" />
      {level !== null && (
        <div aria-hidden className="relative h-4 text-muted-foreground">
          <span data-testid="level-mark" className="absolute -translate-x-1/2" style={{ left: `${(level + 10) * 5}%` }}>▲</span>
        </div>
      )}
      <div className="flex flex-wrap items-center gap-1">
        <span className="grow">{turned(angle)}{level !== null && angle === level ? ' (level)' : ''}</span>
        {level !== null && angle !== level && <Button variant="ghost" size="sm" aria-label={`Level ${name}`} onPress={() => onChange(level)}>Level</Button>}
        {angle !== 0 && <Button variant="ghost" size="sm" aria-label={`No turn for ${name}`} onPress={() => onChange(0)}>No turn</Button>}
        {angle !== proposed && <Button variant="ghost" size="sm" aria-label={`Reset ${name}`} onPress={() => onChange(proposed)}>Reset</Button>}
      </div>
    </div>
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
  const [angles, setAngles] = useState<Record<string, number>>({}) // tiles turned by hand, by question and place
  const [reasons, setReasons] = useState(false)
  const busy = useRef(false), t0 = useRef(Date.now())
  const step = `${item?.id ?? ''}|${item?.ask ?? ''}|${shape?.name ?? ''}`
  useEffect(() => { t0.current = Date.now(); setAngles({}) }, [step])
  // asked apart from the pictures, so that a slow or missing estimate holds nothing up
  const estimate = useQuery({ queryKey: ['crops', 'level', s?.round, item?.id], queryFn: () => api.cropsLevel(item!.id), enabled: !!item, staleTime: Infinity, retry: false })
  const level = estimate.data?.level ?? null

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
  const tiles = shape ? shape.proposals : winners.map(r => ({ angle: r.answer!.angle!, box: r.answer!.box!, why: [] as string[] }))
  /** A tile as it stands: turned by hand or as proposed, its box shrunk as far as the turn needs. */
  const shown = (i: number) => {
    const p = tiles[i]!, angle = angles[`${step}|${i}`] ?? p.angle
    return angle === p.angle || !item ? { angle: p.angle, box: p.box } : { angle: Math.round(angle * 100) / 100, box: fitBox(p.box, angle, item.width, item.height) }
  }
  const take = (i: number) => {
    if (!tiles[i]) return
    if (shape) send(i, { ratio: shape.name, ...shown(i) })
    else send(winners[i]!.name, shown(i))
  }
  const same = () => send('same', shape ? { ratio: shape.name } : {})
  const none = () => { if (shape) send('none', { ratio: shape.name }) }
  const undo = () => void act(api.cropsUndo)
  const more = () => send('more')
  const count = tiles.length
  // the frame as taken has the camera's shape, so it is one of the answers to that question as to the last one, and only for reference beside another shape
  const canLeave = !shape || shape.name === 'original'
  const leave = () => send('leave', shape ? { ratio: shape.name } : {})

  const shortcuts: Shortcut[] = [
    ...[0, 1, 2, 3, 4].map(i => ({ keys: [String(i + 1)], label: `Crop ${i + 1}`, run: () => take(i), disabled: !item || i >= count })),
    { keys: ['0'], label: 'Leave as is', run: leave, disabled: !item || !canLeave },
    { keys: ['n'], label: 'None of this shape', run: none, disabled: !shape },
    { keys: ['d'], label: 'No real difference', run: same, disabled: !item || count < 2 },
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
            <div className="grid grid-cols-2 items-start gap-3 lg:grid-cols-3">
              <figure className={item.crops_first ? 'order-last grid gap-1' : 'grid gap-1'}>
                {canLeave
                  ? <button type="button" onClick={leave}><Crop src={src} width={item.width} height={item.height} box={[0, 0, 1, 1]} label="The frame as taken" /></button>
                  : <Crop src={src} width={item.width} height={item.height} box={[0, 0, 1, 1]} label="The frame as taken" />}
                <figcaption className="type-body-sm text-muted-foreground">{canLeave ? 'As taken (leave it)' : 'As taken (for reference)'}</figcaption>
              </figure>
              {tiles.map((p, i) => {
                const now = shown(i), winner = shape ? null : winners[i]!
                const name = winner ? (item.ask === 'compare' ? `the ${winner.name} crop` : `your ${winner.name} crop`) : `crop ${i + 1}`
                const label = winner ? name[0]!.toUpperCase() + name.slice(1) : `Proposed crop ${i + 1}`
                const about = winner?.name
                return (
                  <figure key={`${step}|${i}`} className="grid gap-1">
                    <button type="button" onClick={() => take(i)}>
                      <Crop src={src} width={item.width} height={item.height} box={now.box} angle={now.angle} label={label} />
                    </button>
                    <figcaption className="grid gap-1 type-body-sm text-muted-foreground">
                      <span>{i + 1}{about ? `: ${about}` : ''}</span>
                      <Level name={name} angle={now.angle} proposed={p.angle} level={level} onChange={a => setAngles(v => ({ ...v, [`${step}|${i}`]: a }))} />
                      {shape && reasons && <span>{p.why.join(', ') || 'no one rule stands out'}</span>}
                    </figcaption>
                  </figure>
                )
              })}
            </div>
            <div role="group" aria-label="Other answers" className="sticky bottom-0 flex flex-wrap gap-2 bg-background py-2">
              {shape && <Button onPress={none}>None of these</Button>}
              {canLeave && <Button onPress={leave}>Leave as is</Button>}
              {count > 1 && <Button variant="ghost" onPress={same}>No real difference</Button>}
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
