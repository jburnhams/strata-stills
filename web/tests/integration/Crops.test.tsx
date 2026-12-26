import { describe, expect, it } from 'vitest'
import { fireEvent, screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { http, HttpResponse } from 'msw'
import { open } from '../utils/render'
import { mock, server } from '../utils/server'
import { fitBox, inside } from '../../src/cropGeometry'

const sent = () => mock.picks.map(p => [p.id, p.ratio ?? '', p.choice])
const click = (name: string) => userEvent.click(screen.getByRole('button', { name }))

describe('the crop page', () => {
  it('asks for the best of each shape, then which is preferred, and takes one back', async () => {
    open('/crops')
    expect(await screen.findByText("The best crop in the camera's shape?")).toBeInTheDocument()
    expect(screen.queryByText('thirds')).not.toBeInTheDocument()
    await click('Show why')
    expect(screen.getByText('thirds')).toBeInTheDocument()
    await userEvent.click(screen.getByRole('img', { name: 'Proposed crop 2' }))
    expect(await screen.findByText('The best 1:1 crop?')).toBeInTheDocument()
    await click('None of these')
    await userEvent.click(await screen.findByRole('img', { name: 'Your original crop' }))
    expect(await screen.findByText('1 of 2 pictures done')).toBeInTheDocument()
    expect(sent()).toEqual([['p1', 'original', 1], ['p1', '1:1', 'none'], ['p1', '', 'original']])
    expect(mock.picks[0]).toMatchObject({ angle: 2, box: [0.3, 0.3, 0.7, 0.7] })
    await click('Undo')
    expect(await screen.findByText('0 of 2 pictures done')).toBeInTheDocument()
  })

  it('lets the angle of a proposal be nudged before it is taken', async () => {
    open('/crops')
    await userEvent.click(await screen.findByRole('button', { name: 'Adjust crop 2' }))
    const slider = screen.getByRole('slider')
    expect(screen.getByText('Angle: turned 2.0° anticlockwise')).toBeInTheDocument()
    fireEvent.change(slider, { target: { value: '-3' } })
    expect(screen.getByText('Angle: turned 3.0° clockwise')).toBeInTheDocument()
    await click('No turn')
    expect(screen.getByText('Angle: not turned')).toBeInTheDocument()
    await click('Reset')
    await click('Back')
    await click('Adjust crop 1')
    fireEvent.change(screen.getByRole('slider'), { target: { value: '5' } })
    await click('Use this')
    await screen.findByText('The best 1:1 crop?')
    expect(mock.picks[0]).toMatchObject({ choice: 0, angle: 5 })
    const [p] = mock.picks
    expect(inside(p!.box!, 5, 600, 400)).toBe(true)
  })

  it('answers from the keys and the buttons', async () => {
    open('/crops')
    await screen.findByText("The best crop in the camera's shape?")
    await userEvent.keyboard('n')
    await screen.findByText('The best 1:1 crop?')
    await userEvent.keyboard('1')
    await screen.findByText('And which of these do you prefer?')
    await userEvent.keyboard('0')
    await screen.findByText('1 of 2 pictures done')
    await userEvent.keyboard('z')
    await screen.findByText('And which of these do you prefer?')
    await click('Leave as is')
    await screen.findByText('1 of 2 pictures done')
    await userEvent.keyboard('s')
    expect(await screen.findByText('All answered')).toBeInTheDocument()
    await click('Undo')
    await screen.findByText('1 of 2 pictures done')
    await click('Skip the picture')
    await waitFor(() => expect(sent().at(-1)).toEqual(['p2', '', 'skip']))
  })

  it('takes the frame as taken and a winner by its number at the last step', async () => {
    open('/crops')
    await screen.findByText("The best crop in the camera's shape?")
    await userEvent.keyboard('1')
    await screen.findByText('The best 1:1 crop?')
    await userEvent.keyboard('2')
    await screen.findByText('And which of these do you prefer?')
    await userEvent.keyboard('2')
    await screen.findByText('1 of 2 pictures done')
    expect(sent().at(-1)).toEqual(['p1', '', '1:1'])
    await userEvent.keyboard('n')
    await screen.findByText('The best 1:1 crop?')
    await userEvent.keyboard('n')
    await screen.findByText('And which of these do you prefer?')
    await userEvent.click(await screen.findByRole('img', { name: 'The frame as taken' }))
    await screen.findByText('All answered')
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
  it('leaves a box that fits and shrinks one that does not, keeping its shape', () => {
    expect(fitBox([0.2, 0.2, 0.8, 0.8], 3, 600, 400)).toEqual([0.2, 0.2, 0.8, 0.8])
    for (const box of [[0, 0, 1, 1], [0, 0, 0.3, 0.3]] as const) {
      const got = fitBox([...box], 5, 600, 400)
      expect(inside(got, 5, 600, 400)).toBe(true)
      expect((got[2] - got[0]) / (got[3] - got[1])).toBeCloseTo(1, 5)
    }
  })
})
