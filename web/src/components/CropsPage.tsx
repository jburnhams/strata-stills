// "Which of these would you use?": one picture, the frame as taken and five proposed crops of it. Tap one. Built for a phone like the arena: no motion, one tap answers,
// and the answer can be taken back. The proposals are shown in an order that says nothing about how they were ranked (the server's doing).
import { useEffect, useRef, useState } from 'react'
import { Link } from 'react-router'
import { useQueryClient } from '@tanstack/react-query'
import { Alert, Button, ColorSchemeChoice, DataView, EmptyState, HttpError, KeysLegend, PageHeader, Skeleton, useHotkeys, useLoad, type Shortcut } from 'strata-react'
import { api, cropsImageUrl, type CropBox, type CropChoice, type CropsState } from '../api'
import { href } from '../route'

const KEY = ['crops']

/** The part `box` of a picture of width x height, drawn from the one file the whole frame comes from. */
export function Crop({ src, width, height, box, label }: { src: string; width: number; height: number; box: CropBox; label: string }) {
  const [l, t, r, b] = box
  return (
    <svg viewBox={`${l * width} ${t * height} ${(r - l) * width} ${(b - t) * height}`} className="h-auto max-h-96 w-full" role="img" aria-label={label}>
      <image href={src} width={width} height={height} />
    </svg>
  )
}

export default function CropsPage() {
  const client = useQueryClient()
  const state = useLoad({ queryKey: KEY, queryFn: api.cropsNext, staleTime: Infinity, retry: false })
  const s = state.status === 'ready' ? state.data : null
  const item = s?.item ?? null
  const [failure, setFailure] = useState<string | null>(null)
  const busy = useRef(false), t0 = useRef(Date.now())
  useEffect(() => { t0.current = Date.now() }, [item?.id])

  const act = async (f: () => Promise<CropsState>) => {
    if (busy.current) return
    busy.current = true; setFailure(null)
    try { client.setQueryData(KEY, await f()) }
    catch (e) { setFailure(e instanceof HttpError && e.reason ? e.reason : e instanceof Error ? e.message : String(e)); void client.invalidateQueries({ queryKey: KEY }) }
    finally { busy.current = false }
  }
  const pick = (c: CropChoice) => { if (s?.round && item) void act(() => api.cropsPick(s.round!, item.id, c, Date.now() - t0.current)) }
  const undo = () => void act(api.cropsUndo)

  const shortcuts: Shortcut[] = [
    ...[0, 1, 2, 3, 4].map(i => ({ keys: [String(i + 1)], label: `Crop ${i + 1}`, run: () => pick(i), disabled: !item || i >= item.boxes.length })),
    { keys: ['0'], label: 'Leave as is', run: () => pick('leave'), disabled: !item },
    { keys: ['n'], label: 'None are right', run: () => pick('none'), disabled: !item },
    { keys: ['s'], label: 'Skip', run: () => pick('skip'), disabled: !item },
    { keys: ['z'], label: 'Undo', run: undo, disabled: !s?.done },
  ]
  useHotkeys(shortcuts)

  return (
    <main className="mx-auto grid max-w-screen-2xl gap-4 px-4 py-4">
      <PageHeader title="Which would you use?" scope={s?.round ? `${s.done} of ${s.total} answered` : undefined} actions={<>
        <Link to={href.projects()} className="type-body-sm">Projects</Link>
        <ColorSchemeChoice compact />
      </>} />
      <DataView state={state} isEmpty={x => !x.item} skeleton={<Skeleton className="aspect-3/1 w-full" />}
        empty={<EmptyState title={s?.round ? 'All answered' : 'No round yet'}>{s?.round ? 'Every picture of this round has an answer.' : 'Make one with scripts/crop_round.py.'}</EmptyState>}>
        {() => item && (
          <div className="grid gap-3">
            <div className="grid grid-cols-2 items-start gap-3 lg:grid-cols-3">
              <button type="button" className="grid gap-1 text-left" onClick={() => pick('leave')}>
                <Crop src={cropsImageUrl(item.id)} width={item.width} height={item.height} box={[0, 0, 1, 1]} label="The frame as taken" />
                <span className="type-body-sm text-muted-foreground">As taken (leave it)</span>
              </button>
              {item.boxes.map((box, i) => (
                <button key={`${item.id}-${i}`} type="button" className="grid gap-1 text-left" onClick={() => pick(i)}>
                  <Crop src={cropsImageUrl(item.id)} width={item.width} height={item.height} box={box} label={`Proposed crop ${i + 1}`} />
                  <span className="type-body-sm text-muted-foreground">{i + 1}</span>
                </button>
              ))}
            </div>
            <div role="group" aria-label="Other answers" className="sticky bottom-0 flex flex-wrap gap-2 bg-background py-2">
              <Button onPress={() => pick('leave')}>Leave as is</Button>
              <Button variant="ghost" onPress={() => pick('none')}>None are right</Button>
              <Button variant="ghost" onPress={() => pick('skip')}>Skip</Button>
              <Button variant="ghost" onPress={undo}>Undo</Button>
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
