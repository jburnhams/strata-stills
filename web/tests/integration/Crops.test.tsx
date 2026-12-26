import { describe, expect, it } from 'vitest'
import { screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { http, HttpResponse } from 'msw'
import { open } from '../utils/render'
import { mock, server } from '../utils/server'

const answered = () => mock.picks.map(p => [p.id, p.choice])

describe('the crop page', () => {
  it('shows the frame and the proposals, takes a tap for each picture, and takes one back', async () => {
    open('/crops')
    expect(await screen.findByRole('img', { name: 'The frame as taken' })).toBeInTheDocument()
    expect(screen.getByText('0 of 2 answered')).toBeInTheDocument()
    await userEvent.click(screen.getByRole('img', { name: 'Proposed crop 2' }))
    expect(await screen.findByText('1 of 2 answered')).toBeInTheDocument()
    await userEvent.click(screen.getByRole('button', { name: 'None are right' }))
    expect(await screen.findByText('All answered')).toBeInTheDocument()
    expect(answered()).toEqual([['p1', 1], ['p2', 'none']])
    await userEvent.click(screen.getByRole('button', { name: 'Undo' }))
    expect(await screen.findByText('1 of 2 answered')).toBeInTheDocument()
  })

  it('answers from the keys and the buttons', async () => {
    open('/crops')
    await screen.findByRole('img', { name: 'The frame as taken' })
    await userEvent.keyboard('0')
    await screen.findByText('1 of 2 answered')
    await userEvent.keyboard('z')
    await screen.findByText('0 of 2 answered')
    await userEvent.click(screen.getByRole('button', { name: 'Leave as is' }))
    await screen.findByText('1 of 2 answered')
    await userEvent.click(screen.getByRole('button', { name: 'Skip' }))
    await waitFor(() => expect(answered()).toEqual([['p1', 'leave'], ['p2', 'skip']]))
  })

  it('takes the whole frame as leave as is, and the number and n keys', async () => {
    open('/crops')
    await userEvent.click(await screen.findByRole('img', { name: 'The frame as taken' }))
    await screen.findByText('1 of 2 answered')
    await userEvent.click(screen.getByRole('button', { name: 'Undo' }))
    await screen.findByText('0 of 2 answered')
    await userEvent.keyboard('1')
    await screen.findByText('1 of 2 answered')
    await userEvent.keyboard('n')
    await screen.findByText('All answered')
    expect(answered()).toEqual([['p1', 0], ['p2', 'none']])
  })

  it('says how to make a round when there is none', async () => {
    server.use(http.get('/api/crops/next', () => HttpResponse.json({ round: null, done: 0, total: 0, item: null })))
    open('/crops')
    expect(await screen.findByText('No round yet')).toBeInTheDocument()
  })

  it('says why an answer was refused', async () => {
    server.use(http.post('/api/crops/pick', () => HttpResponse.json({ detail: 'the round has changed' }, { status: 404 })))
    open('/crops')
    await screen.findByRole('img', { name: 'The frame as taken' })
    await userEvent.keyboard('s')
    expect(await screen.findByRole('alert')).toHaveTextContent('the round has changed')
  })
})
