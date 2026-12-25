import { beforeEach, describe, expect, it } from 'vitest'
import { fireEvent, screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { http, HttpResponse } from 'msw'
import type { Item, Stage } from '../../src/api'
import { open } from '../utils/render'
import { items, mock, server } from '../utils/server'

const A1 = '/p/demo/i/abcd1234~A_1'
const stages: Stage[] = [{ stage: 'develop', highlight_contrast: 0.8 }, { stage: 'look', variant: 'auto5' }, { stage: 'encode', format: 'jpeg', quality: 90 }]
const gen = (key: string, st: Stage[]) => ({ id: 'gen-' + key, label: 'Generated ' + key, path: `/p/${key}.jpg`, kind: 'generated' as const, ext: '.jpg', key, preset: 'best', stages: st, summary: 'JPEG q90', source_variant: 'raw' })
const auto = gen('auto', stages), fixed = gen('fixed', [...stages.slice(0, 2), { stage: 'adjust', brightness: 0.3, warmth: 0, tint: 0 }, stages[2]])
const serve = (primary: string) => server.use(http.get('/api/project/item', () => HttpResponse.json({ ...items[0], primary, variants: [...items[0].variants, auto, fixed] } satisfies Item)))
const slider = (name: string) => screen.findByRole('slider', { name })
const picture = (name = /^With your correction/) => screen.getByRole('img', { name })

describe('correcting a picture', () => {
  beforeEach(() => serve('gen-auto'))

  it('is offered for a picture the app made, not for a source file', async () => {
    serve('raw'); open(A1)
    await screen.findByRole('img', { name: /^Levelled/ })
    expect(screen.queryByRole('heading', { name: 'Correct this picture' })).toBeNull()
  })

  it('shows the change at once and makes it with everything else as it was', async () => {
    open(A1)
    const make = await screen.findByRole('button', { name: 'Make this picture' })
    expect(make).toBeDisabled(); expect(picture(/^Original/).style.filter).toBe(''); expect(picture(/^Original/).getAttribute('src')).toContain('transform=original')
    fireEvent.change(await slider('Brightness'), { target: { value: '0.5' } }); fireEvent.change(await slider('Warmth'), { target: { value: '-0.2' } })
    expect(picture().style.filter).toContain('#correction'); expect(document.querySelector('#correction feFuncR')?.getAttribute('tableValues')?.split(' ')).toHaveLength(129)
    expect(picture(/^As made/).style.filter).toBe(''); expect(picture(/^As made/).getAttribute('src')).toBe(picture().getAttribute('src')) // the same view of the same picture, without the change
    expect(screen.getByText(/not made yet/)).toBeInTheDocument()
    await userEvent.click(make)
    await waitFor(() => expect(mock.generates).toHaveLength(1))
    expect(mock.generates[0]).toEqual({ variant: 'raw', preset: 'best', stages: [stages[0], stages[1], { stage: 'adjust', brightness: 0.5, warmth: -0.2, tint: 0 }, stages[2]] })
  })

  it('goes back to what was made, or to no correction, and shows the picture that already is that', async () => {
    serve('gen-fixed'); mock.exists = true; mock.existingVariant = 'gen-auto'; open(A1)
    expect(await slider('Brightness')).toHaveValue('0.3')
    fireEvent.change(await slider('Tint'), { target: { value: '0.4' } })
    await userEvent.click(screen.getByRole('button', { name: 'Undo changes' })); expect(await slider('Tint')).toHaveValue('0'); expect(await slider('Brightness')).toHaveValue('0.3')
    await userEvent.click(screen.getByRole('button', { name: 'No correction' })); expect(await slider('Brightness')).toHaveValue('0')
    await userEvent.click(screen.getByRole('button', { name: 'Make this picture' }))
    await waitFor(() => expect(screen.getByRole('combobox', { name: 'Variant shown' })).toHaveValue('gen-auto'))
  })

  it('leaves the arrow keys to the sliders while one has the focus', async () => {
    open(A1)
    const s = await slider('Brightness')
    await screen.findByRole('link', { name: /Next/ })
    s.focus(); await userEvent.keyboard('{ArrowRight}')
    expect(screen.getByRole('heading', { level: 1 })).toHaveTextContent('A_1')
    s.blur(); await userEvent.keyboard('{ArrowRight}')
    await waitFor(() => expect(screen.queryByRole('link', { name: /Next/ })).toBeNull())
  })

  it('copies a made correction to the pictures chosen', async () => {
    serve('gen-fixed'); open(A1)
    await userEvent.click(await screen.findByRole('button', { name: 'Copy this correction to other pictures' }))
    const grid = within(await screen.findByRole('grid', { name: 'Pictures to copy the correction to' }))
    expect(screen.getByRole('button', { name: 'Copy to the chosen pictures' })).toBeDisabled()
    expect(grid.queryByRole('row', { name: /A_1/ })).toBeNull(); expect(grid.queryByRole('row', { name: /A_3/ })).toBeNull()
    await userEvent.click(grid.getByRole('row', { name: /A_2/ }))
    await userEvent.click(screen.getByRole('button', { name: /Copy to 1\spicture/ }))
    await waitFor(() => expect(mock.copies).toEqual([{ variant: 'gen-fixed', items: ['abcd1234~A_2'] }]))
    expect(await screen.findByText(/Making 1\spicture with this correction/)).toBeInTheDocument()
    await userEvent.click(screen.getByRole('button', { name: 'Show jobs' })); expect(location.hash).toBe('#/jobs'); location.hash = ''
  })

  it('says so when the chosen pictures already have the correction', async () => {
    serve('gen-fixed'); server.use(http.post('/api/project/correction/copy', () => HttpResponse.json({ queued: 0, existing: 1 }))); open(A1)
    await userEvent.click(await screen.findByRole('button', { name: 'Copy this correction to other pictures' }))
    await userEvent.click(within(await screen.findByRole('grid', { name: 'Pictures to copy the correction to' })).getByRole('row', { name: /A_2/ }))
    await userEvent.click(screen.getByRole('button', { name: /Copy to 1\spicture/ }))
    expect(await screen.findByText('These pictures already have this correction')).toBeInTheDocument()
  })
})
