import { describe, expect, it } from 'vitest'
import type { Stage } from '../../src/api'
import { NONE, correctionOf, curve, gains, previewTables, withCorrection } from '../../src/correction'

const near = (a: number[], b: number[], digits: number) => { expect(a).toHaveLength(b.length); a.forEach((v, i) => expect(v).toBeCloseTo(b[i], digits)) }

describe('a correction', () => {
  it('has the same numbers as the server (tests/unit/test_adjust.py SAME)', () => {
    const g = gains({ brightness: 0.5, warmth: 0.3, tint: -0.2 })
    near(g, [1.397905, 1.447202, 1.135452], 5)
    near(g.flatMap(k => [0.02, 0.4, 0.9].map(x => curve(x, k))), [0.027958, 0.468151, 0.958547, 0.028944, 0.475761, 0.961736, 0.022709, 0.424732, 0.929936], 5)
    near([0.02, 0.4, 0.7, 0.9].map(x => curve(x, 0.5)), [0.01, 0.285865, 0.52152, 0.775281], 5)
  })

  it('is previewed from the picture it was made with: taken back first, then the new one', () => {
    const from = { brightness: 0.5, warmth: 0.2, tint: 0 }, to = { brightness: -0.3, warmth: 0, tint: 0.1 }
    const [same] = previewTables(from, from); same.forEach((v, i) => expect(v).toBeCloseTo(i / 128, 3))
    const t = previewTables(from, to), a = gains(from), b = gains(to)
    for (const c of [0, 1, 2]) { const at = curve(0.4, a[c]) * 128, i = Math.floor(at), seen = t[c][i] + (t[c][i + 1] - t[c][i]) * (at - i); expect(seen).toBeCloseTo(curve(0.4, b[c]), 3) }
  })

  it('is read from the stages and laid in before the encoding', () => {
    const st: Stage[] = [{ stage: 'develop' }, { stage: 'look', variant: 'auto5' }, { stage: 'encode', quality: 90 }], c = { brightness: 0.3, warmth: 0, tint: -0.1 }
    expect(correctionOf(st)).toEqual(NONE); expect(correctionOf(undefined)).toEqual(NONE)
    const once = withCorrection(st, c)
    expect(once.map(s => s.stage)).toEqual(['develop', 'look', 'adjust', 'encode']); expect(correctionOf(once)).toEqual(c)
    expect(withCorrection(once, NONE).filter(s => s.stage === 'adjust')).toHaveLength(1)
  })
})
