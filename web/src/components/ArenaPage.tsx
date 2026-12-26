// One question, asked hundreds of times a day: "Which of these two is better?" The arena's votes are the only ratings that train the model, so this screen is built for speed and for not knowing
// which version is which: strata-react's Compare with `blind` (the pictures are called Left and Right, and are served under neutral addresses, img/<token>/left), one zoom and pan for both,
// swipe, blink and full screen for looking closely. Answers are single keys from one list that also draws the legend (← → ↓ S Z, and 1 2 to flag a side), and nothing moves when you answer
// (ux-research ux-character.md: done 100+ times a day, so no motion). The next pair is fetched, and its pictures loaded, while this one is judged; a pair is shown only once both pictures are in.
// The pictures are as big as the window allows with everything else still in view, so there is never a scroll bar to reach the answer (fit.ts).
// A flag says something is wrong with one picture: the pair is not counted, and the flag goes to the fix queue on the Arena flags screen.
import { useEffect, useRef, useState } from 'react'
import { Link, useSearchParams } from 'react-router'
import { useQueryClient } from '@tanstack/react-query'
import { Alert, Button, ColorSchemeChoice, Compare, DataTable, DataView, Dialog, Disclosure, EmptyState, HttpError, KeysLegend, PageHeader, Skeleton, TableSkeleton, Toggle, format, toast, useHotkeys, useLoad, type Column, type CompareMode, type Shortcut } from 'strata-react'
import { api, arenaImageUrl, type ArenaChoice, type ArenaCrop, type ArenaPair, type ArenaSide, type HeadToHead, type VariantRating } from '../api'
import { href } from '../route'
import { useFitFrames } from '../fit'

const LABEL = 'Two versions of one picture'

/** A pair to judge, or the server's reason there is none (no pictures built yet, an unknown set). */
export type Next = { pair: ArenaPair } | { none: string }

/** The arena's own query (`set`, `want`) passed on to the server; anything else in the address is not its business. */
export function arenaQuery(params: URLSearchParams): string {
  const o = new URLSearchParams()
  for (const k of ['set', 'want']) { const v = params.get(k); if (v) o.set(k, v) }
  const q = o.toString()
  return q ? '?' + q : ''
}

/** Loads one picture into the browser's cache; settles when it has loaded or failed (a failed one shows Compare's `missing` sentence, which is an answer too). */
export function loaded(src: string, tries = 3): Promise<void> {
  return new Promise(res => {
    const i = new Image()
    i.onload = () => res()
    i.onerror = () => { if (tries <= 1) res(); else setTimeout(() => void loaded(src, tries - 1).then(res), 1000) }
    i.src = src
  })
}

/** The round's progress: who leads, who is out, how far to go. Nothing when the arena has no round. */
function Round() {
  const r = useLoad({ queryKey: ['arena', 'ratings', 'round'], queryFn: api.arenaRound })
  const round = r.status === 'ready' ? r.data.round : null
  if (!round) return null
  return (
    <section aria-label="This round" className="grid gap-1 type-body-sm">
      {round.lines.map(line => <p key={line} className="max-w-prose">{line}</p>)}
    </section>
  )
}

/** "Face", "Face 2", "Area", "Area 2": named by what is in the box, never by version. */
export function cropNames(crops: readonly ArenaCrop[]): string[] {
  const seen = { face: 0, area: 0 }
  return crops.map(c => { const i = ++seen[c.kind]; return (c.kind === 'face' ? 'Face' : 'Area') + (i > 1 ? ` ${i}` : '') })
}

/** The box of a close-up, drawn over a picture (Compare's `markup` layer). */
export function outline(crop: ArenaCrop) {
  const [x, y, width, height] = crop.box
  return ({ size: [w, h] }: { size: readonly [number, number] }) => (
    <svg viewBox={`0 0 ${w} ${h}`} className="size-full" aria-hidden="true">
      <rect data-testid="marked" x={x * w} y={y * h} width={width * w} height={height * h} fill="none" stroke="white" strokeWidth={2} vectorEffect="non-scaling-stroke" />
    </svg>
  )
}

/** The close-ups under the two pictures, left under left, in the same places on both sides, small enough to take in together. Pointing at or touching a row marks its box on
 *  the pictures; pressing it shows the two larger. */
function CloseUps({ crops, mark, open }: { crops: ArenaCrop[]; mark: (c: ArenaCrop | null) => void; open: (c: ArenaCrop) => void }) {
  const names = cropNames(crops)
  if (!crops.length) return null
  return (
    <section aria-label="Close-ups" className="grid grid-cols-2 items-start gap-3">
      {(['left', 'right'] as const).map(side => (
        <div key={side} className="grid grid-cols-1 items-start gap-2 sm:grid-cols-2 lg:grid-cols-3">
          {crops.map((c, i) => (
            <button key={c[side]} type="button" aria-label={`Compare ${names[i]} larger, from the ${side}`} className="grid cursor-zoom-in gap-1 text-left"
              onPointerEnter={() => mark(c)} onPointerLeave={() => mark(null)} onFocus={() => mark(c)} onBlur={() => mark(null)} onClick={() => open(c)}>
              <span className="type-body-sm text-muted-foreground">{names[i]}</span>
              <img src={arenaImageUrl(c[side])} alt={`${side === 'left' ? 'Left' : 'Right'}, ${names[i]}`} className="w-full" />
            </button>
          ))}
        </div>
      ))}
    </section>
  )
}

/** The next pair, ready only once both its pictures are in the browser: until then no key or button can answer it and its clock has not started,
 *  so a vote is never cast on a picture not yet seen and loading time is never counted as judging time (as the old arena page did). */
async function fetchNext(query: string): Promise<Next> {
  let pair: ArenaPair
  try { pair = await api.arenaNext(query) }
  catch (e) { if (e instanceof HttpError && e.status === 404) return { none: e.reason ?? 'There is nothing to rate yet.' }; throw e }
  await Promise.all([pair.left, pair.right, ...(pair.crops ?? []).flatMap(c => [c.left, c.right])].map(src => loaded(arenaImageUrl(src))))
  return { pair }
}

function Ratings() {
  const r = useLoad({ queryKey: ['arena', 'ratings'], queryFn: () => api.ratings() })
  const variants: Column<VariantRating>[] = [
    { key: 'name', header: 'Version', value: v => v.name },
    { key: 'bt', header: 'Rating', numeric: true, value: v => v.bt },
    { key: 'range', header: '5–95% range', numeric: true, sort: false, cell: v => (v.lo != null && v.hi != null ? `${format.integer(v.lo)} to ${format.integer(v.hi)}` : format.missing) },
    { key: 'elo', header: 'Elo', numeric: true, value: v => v.elo },
    { key: 'votes', header: 'Votes', numeric: true, value: v => v.votes },
  ]
  const pairs: Column<HeadToHead>[] = [
    { key: 'pair', header: 'Pair', value: h => `${h.a} vs ${h.b}` },
    { key: 'a', header: 'First wins', numeric: true, value: h => h.a_wins },
    { key: 'b', header: 'Second wins', numeric: true, value: h => h.b_wins },
    { key: 't', header: 'Equal', numeric: true, value: h => h.ties },
  ]
  return (
    <DataView state={r} isEmpty={() => false} skeleton={<TableSkeleton rows={4} columns={5} />} empty={null}>
      {j => (
        <div className="grid gap-4">
          <p className="max-w-prose type-body-sm text-muted-foreground">
            {format.count(j.votes, 'vote')} on {j.voted_pictures} of {format.count(j.pictures, 'picture')}{j.superseded_votes ? ` (${format.count(j.superseded_votes, 'older vote')} on remade pictures left out)` : ''}.
            Rating is Bradley-Terry on the Elo scale (mean 1500), with the 5–95% range from resampling the votes; Elo is played in time order.
          </p>
          <DataTable caption="Ratings of each version" columns={variants} rows={j.variants} rowKey={v => v.name} initialSort={{ key: 'bt', dir: 'descending' }} />
          <DataTable caption="Head to head" columns={pairs} rows={j.head_to_head} rowKey={h => `${h.a}|${h.b}`} />
        </div>
      )}
    </DataView>
  )
}

export default function ArenaPage() {
  const [params] = useSearchParams()
  const query = arenaQuery(params)
  const client = useQueryClient()
  const [n, setN] = useState(0)
  const key = (i: number) => ['arena', 'pair', query, i]
  const next = useLoad({ queryKey: key(n), queryFn: () => fetchNext(query), staleTime: Infinity, retry: false })
  const pair = next.status === 'ready' && 'pair' in next.data ? next.data.pair : null
  const [mode, setMode] = useState<CompareMode>('side')
  const [flags, setFlags] = useState<Record<ArenaSide, boolean>>({ left: false, right: false })
  const [marked, setMarked] = useState<ArenaCrop | null>(null), [larger, setLarger] = useState<ArenaCrop | null>(null)
  const [zoomMode, setZoomMode] = useState<CompareMode>('side')
  const [votes, setVotes] = useState<number | null>(null), [failure, setFailure] = useState<string | null>(null)
  const busy = useRef(false), t0 = useRef(Date.now())
  const page = useRef<HTMLElement>(null), ratings = useRef<HTMLDivElement>(null)
  const fitted = useFitFrames(LABEL, page, ratings)
  // On a phone the two pictures are stacked: fitting both into one screen makes them too small to judge, so they take the full width and the page scrolls.
  const maxHeight = window.innerWidth < 640 ? undefined : fitted

  // A new pair: its clock starts, its flags are clear, and the one after it is fetched now.
  useEffect(() => {
    if (!pair) return
    t0.current = Date.now(); setFlags({ left: false, right: false }); setMarked(null); setLarger(null)
    void client.prefetchQuery({ queryKey: key(n + 1), queryFn: () => fetchNext(query), staleTime: Infinity })
  }, [pair?.token]) // eslint-disable-line react-hooks/exhaustive-deps

  const advance = () => { client.removeQueries({ queryKey: key(n) }); setN(i => i + 1) }
  const say = (e: unknown) => setFailure(e instanceof Error ? (e instanceof HttpError && e.reason ? e.reason : e.message) : String(e))
  const act = async (f: () => Promise<void>) => {
    if (busy.current) return
    busy.current = true; setFailure(null)
    try { await f() } catch (e) { say(e) } finally { busy.current = false }
  }
  const vote = (c: ArenaChoice) => pair && act(async () => {
    const r = await api.vote(pair.token, c, Date.now() - t0.current)
    if (r.votes != null) setVotes(r.votes)
    void client.invalidateQueries({ queryKey: ['arena', 'ratings'] })
    advance()
  })
  const undo = () => act(async () => {
    const r = await api.undoVote()
    setVotes(r.votes); client.removeQueries({ queryKey: ['arena', 'pair'] }); setN(i => i + 1)
    void client.invalidateQueries({ queryKey: ['arena', 'ratings'] })
    toast.show({ title: 'Vote undone', description: `${format.count(r.votes, 'vote')} now.` })
  })
  const flag = (side: ArenaSide, on: boolean) => pair && act(async () => {
    if (on) await api.flag(pair.token, side, Date.now() - t0.current)
    else await api.unflag(pair.token, side)
    setFlags(f => ({ ...f, [side]: on }))
  })

  const shortcuts: Shortcut[] = [
    { keys: ['ArrowLeft'], label: 'Left is better', run: () => void vote('left'), disabled: !pair },
    { keys: ['ArrowRight'], label: 'Right is better', run: () => void vote('right'), disabled: !pair },
    { keys: ['ArrowDown', 'e'], label: 'Same', run: () => void vote('tie'), disabled: !pair },
    { keys: ['s'], label: 'Skip', run: () => void vote('skip'), disabled: !pair },
    { keys: ['z'], label: 'Undo last vote', run: () => void undo() },
    { keys: ['1'], label: 'Flag left', run: () => void flag('left', !flags.left), disabled: !pair },
    { keys: ['2'], label: 'Flag right', run: () => void flag('right', !flags.right), disabled: !pair },
  ]
  useHotkeys(shortcuts)
  const count = pair ? `${format.count(votes ?? pair.votes, 'vote')}, ${format.count(pair.pool, 'picture')}` : undefined

  return (
    <main ref={page} className="mx-auto grid max-w-screen-2xl gap-4 px-4 py-4">
      <PageHeader title="Which is better?" scope={count} actions={<>
        <Link to={href.projects()} className="type-body-sm">Projects</Link>
        <Link to={href.alerts()} className="type-body-sm">Arena flags</Link>
        <ColorSchemeChoice compact />
      </>} />
      <DataView state={next} isEmpty={x => 'none' in x} skeleton={<Skeleton className="aspect-3/1 w-full" />}
        empty={<EmptyState title="Nothing to rate">{next.status === 'ready' && 'none' in next.data ? next.data.none : ''}</EmptyState>}>
        {() => pair && (
          <div className="grid gap-3">
            <Compare label={LABEL} maxHeight={maxHeight} blind missing="This picture could not be loaded" mode={mode} onModeChange={setMode} modes={['side', 'swipe', 'blink', 'difference']} keys={false}
              markup={marked ? outline(marked) : undefined}
              a={{ id: 'left', label: 'Left', media: { kind: 'image', src: arenaImageUrl(pair.left), alt: 'Left' } }}
              b={{ id: 'right', label: 'Right', media: { kind: 'image', src: arenaImageUrl(pair.right), alt: 'Right' } }} />
            <div data-below=""><CloseUps crops={pair.crops ?? []} mark={setMarked} open={setLarger} /></div>
            <div role="group" aria-label="Your answer" className="sticky bottom-0 z-10 flex flex-wrap items-center gap-2 bg-background py-2">
              <Button onPress={() => void vote('left')}>Left is better</Button>
              <Button onPress={() => void vote('tie')}>Same</Button>
              <Button onPress={() => void vote('right')}>Right is better</Button>
              <Button variant="ghost" onPress={() => void vote('skip')}>Skip</Button>
              <Button variant="ghost" onPress={() => void undo()}>Undo last vote</Button>
              <span className="ml-auto flex gap-2">
                <Toggle label="Flag left" pressed={flags.left} onChange={on => void flag('left', on)} />
                <Toggle label="Flag right" pressed={flags.right} onChange={on => void flag('right', on)} />
              </span>
            </div>
            <Dialog title="Close-up" size="full" open={larger != null} onOpenChange={o => { if (!o) setLarger(null) }}>
              {larger && (
                <Compare label="One box of the two versions" blind maxHeight="70svh" missing="This picture could not be loaded" mode={zoomMode} onModeChange={setZoomMode} modes={['side', 'swipe', 'blink']} keys={false}
                  a={{ id: 'left', label: 'Left', media: { kind: 'image', src: arenaImageUrl(larger.left), alt: 'Left' } }}
                  b={{ id: 'right', label: 'Right', media: { kind: 'image', src: arenaImageUrl(larger.right), alt: 'Right' } }} />
              )}
            </Dialog>
          </div>
        )}
      </DataView>
      {failure && <Alert tone="danger" announce>{failure}</Alert>}
      <Round />
      <KeysLegend shortcuts={shortcuts} />
      <div ref={ratings}><Disclosure summary="Ratings"><div className="pt-3"><Ratings /></div></Disclosure></div>
    </main>
  )
}
