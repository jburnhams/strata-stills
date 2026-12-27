import { describe, expect, it } from 'vitest'
import { fireEvent, screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { http, HttpResponse } from 'msw'
import { open } from '../utils/render'
import { cropsState, mock, server } from '../utils/server'
import { fitBox, inside } from '../../src/cropGeometry'

const sent = () => mock.picks.map(p => [p.id, p.ratio ?? '', p.choice])
const click = (name: string) => userEvent.click(screen.getByRole('button', { name }))

describe('the crop page', () => {
  it('asks one question a picture: a shape, or a comparison', async () => {
    open('/crops')
    expect(await screen.findByText("The best crop in the camera's shape?")).toBeInTheDocument()
    expect(screen.queryByText('thirds')).not.toBeInTheDocument()
    await click('Show why')
    expect(screen.getByText('thirds')).toBeInTheDocument()
    await userEvent.click(screen.getByRole('img', { name: 'Proposed crop 2' }))
    expect(await screen.findByText('Which of these do you prefer?')).toBeInTheDocument()
    expect(screen.getByText('1 of 2 pictures done')).toBeInTheDocument()
    await userEvent.click(screen.getByRole('img', { name: 'The 1:1 crop' }))
    expect(await screen.findByText('All answered')).toBeInTheDocument()
    expect(sent()).toEqual([['p1', 'original', 1], ['p2', '', '1:1']])
    expect(mock.picks[0]).toMatchObject({ angle: 2, box: [0.3, 0.3, 0.7, 0.7] })
    await click('Undo')
    expect(await screen.findByText('1 of 2 pictures done')).toBeInTheDocument()
  })

  it('asks every shape of a picture when the others are wanted, then which is preferred', async () => {
    open('/crops')
    await screen.findByText("The best crop in the camera's shape?")
    await click('Other shapes')
    await waitFor(() => expect(screen.queryByRole('button', { name: 'Other shapes' })).not.toBeInTheDocument())
    await userEvent.keyboard('1')
    await screen.findByText('The best 1:1 crop?')
    await click('None of these')
    await userEvent.click(await screen.findByRole('img', { name: 'Your original crop' }))
    await screen.findByText('1 of 2 pictures done')
    expect(sent()).toEqual([['p1', '', 'more'], ['p1', 'original', 0], ['p1', '1:1', 'none'], ['p1', '', 'original']])
    await userEvent.keyboard('o')
    await screen.findByText("The best crop in the camera's shape?")
  })

  it("takes the frame as taken as the answer for the camera's shape, and not for another", async () => {
    open('/crops')
    await userEvent.click(await screen.findByRole('img', { name: 'The frame as taken' }))
    await waitFor(() => expect(sent()).toEqual([['p1', 'original', 'leave']]))
    await click('Undo')
    await click('Other shapes')
    await userEvent.keyboard('0')
    await screen.findByText('The best 1:1 crop?')
    expect(sent().at(-1)).toEqual(['p1', 'original', 'leave'])
    expect(screen.queryByRole('button', { name: 'Leave as is' })).not.toBeInTheDocument()
    expect(screen.queryByRole('button', { name: 'The frame as taken' })).not.toBeInTheDocument()
  })

  it('turns any crop from a slider in view, and takes it as turned', async () => {
    open('/crops')
    const slider = await screen.findByRole('slider', { name: 'Angle of crop 1' })
    expect(screen.queryByTestId('level-mark')).not.toBeInTheDocument()
    fireEvent.change(slider, { target: { value: '5' } })
    await userEvent.click(screen.getByRole('img', { name: 'Proposed crop 1' }))
    await screen.findByText('Which of these do you prefer?')
    expect(mock.picks[0]).toMatchObject({ choice: 0, angle: 5 })
    expect(inside(mock.picks[0]!.box!, 5, 600, 400)).toBe(true)
    fireEvent.change(screen.getByRole('slider', { name: 'Angle of the 1:1 crop' }), { target: { value: '-3' } })
    await userEvent.click(screen.getByRole('img', { name: 'The 1:1 crop' }))
    await screen.findByText('All answered')
    expect(mock.picks[1]).toMatchObject({ choice: '1:1', angle: -3 })
  })

  it('draws each crop in an element of its own shape, so nothing beside it shows', async () => {
    open('/crops')
    const tile = await screen.findByRole('img', { name: 'Proposed crop 1' })
    const [, , w, h] = tile.getAttribute('viewBox')!.split(' ').map(Number)
    expect(tile.style.aspectRatio.replace(/\s/g, '')).toBe(`${w}/${h}`)
  })

  it('marks the level estimate and snaps to it', async () => {
    server.use(http.get('/api/crops/level/:id', () => HttpResponse.json({ level: -1.3 })))
    open('/crops')
    expect((await screen.findAllByTestId('level-mark')).length).toBe(2)
    const slider = screen.getByRole('slider', { name: 'Angle of crop 1' })
    fireEvent.change(slider, { target: { value: '-1.6' } })
    expect(slider).toHaveValue('-1.3')
    fireEvent.change(slider, { target: { value: '3' } })
    expect(slider).toHaveValue('3')
    await click('Level crop 1')
    expect(slider).toHaveValue('-1.3')
    await click('No turn for crop 1')
    expect(slider).toHaveValue('0')
    fireEvent.change(slider, { target: { value: '4' } })
    await click('Reset crop 1')
    expect(slider).toHaveValue('0')
  })

  it('puts the crops before the frame as taken when the rule is very sure of a crop', async () => {
    server.use(http.get('/api/crops/next', () => HttpResponse.json({ ...cropsState(), item: { ...cropsState().item!, crops_first: true } })))
    open('/crops')
    const frame = await screen.findByRole('img', { name: 'The frame as taken' })
    expect(frame.closest('figure')).toHaveClass('order-last')
  })

  it('takes "no real difference" as an answer', async () => {
    open('/crops')
    await screen.findByText("The best crop in the camera's shape?")
    await click('No real difference')
    await screen.findByText('Which of these do you prefer?')
    await userEvent.keyboard('d')
    await screen.findByText('All answered')
    expect(sent()).toEqual([['p1', 'original', 'same'], ['p2', '', 'same']])
  })

  it('answers from the keys and the buttons', async () => {
    open('/crops')
    await screen.findByText("The best crop in the camera's shape?")
    await userEvent.keyboard('n')
    await screen.findByText('Which of these do you prefer?')
    await userEvent.keyboard('0')
    await screen.findByText('All answered')
    await click('Undo')
    await screen.findByText('Which of these do you prefer?')
    await click('Leave as is')
    await screen.findByText('All answered')
    await userEvent.keyboard('z')
    await screen.findByText('Which of these do you prefer?')
    await userEvent.keyboard('2')
    await screen.findByText('All answered')
    await click('Undo')
    await screen.findByText('Which of these do you prefer?')
    await userEvent.click(screen.getByRole('img', { name: 'The frame as taken' }))
    await screen.findByText('All answered')
    await click('Undo')
    await click('Skip the picture')
    await waitFor(() => expect(sent().at(-1)).toEqual(['p2', '', 'skip']))
  })

  it('says how to make a round when there is none', async () => {
    server.use(http.get('/api/crops/next', () => HttpResponse.json({ round: null, done: 0, total: 0, item: null })))
    open('/crops')
    expect(await screen.findByText('No round yet')).toBeInTheDocument()
  })

  it('says why an answer was refused', async () => {
    server.use(http.post('/api/crops/pick', () => HttpResponse.json({ detail: 'the round has changed' }, { status: 404 })))
    open('/crops')
    await screen.findByText("The best crop in the camera's shape?")
    await userEvent.keyboard('s')
    expect(await screen.findByRole('alert')).toHaveTextContent('the round has changed')
  })
})

describe('fitting a box to a turned picture', () => {
  it('draws a box in a corner the turn leaves blank towards the middle', () => {
    const got = fitBox([0, 0, 0.1, 0.1], 10, 600, 400)
    expect(inside(got, 10, 600, 400)).toBe(true)
    expect(got[0]).toBeGreaterThan(0)
  })

  it('leaves a box that fits and shrinks one that does not, keeping its shape', () => {
    expect(fitBox([0.2, 0.2, 0.8, 0.8], 3, 600, 400)).toEqual([0.2, 0.2, 0.8, 0.8])
    for (const box of [[0, 0, 1, 1], [0, 0, 0.3, 0.3]] as const) {
      const got = fitBox([...box], 5, 600, 400)
      expect(inside(got, 5, 600, 400)).toBe(true)
      expect((got[2] - got[0]) / (got[3] - got[1])).toBeCloseTo(1, 5)
    }
  })
})
