// The person's correction of a finished picture (brightness, warmth, tint), as the browser shows it before it is made. The arithmetic is src/stratastills/adjust.py's: one
// curve per channel, so an SVG transfer table draws it on the picture already there. Both test suites hold the two to the same numbers; change them together.
import type { Stage } from './api'

export interface Correction { brightness: number; warmth: number; tint: number }
export const NONE: Correction = { brightness: 0, warmth: 0, tint: 0 }
export const LIMITS: Correction = { brightness: 2, warmth: 1, tint: 1 }
const KNEE = 0.6, LUMA = [0.2126, 0.7152, 0.0722]

/** The correction a picture was made with (none: all 0). */
export function correctionOf(stages: Stage[] | undefined): Correction {
  const s = stages?.find(x => x.stage === 'adjust')
  return { brightness: Number(s?.brightness ?? 0), warmth: Number(s?.warmth ?? 0), tint: Number(s?.tint ?? 0) }
}

/** The same stages with another correction; the server leaves out one that is all 0. */
export const withCorrection = (stages: Stage[], c: Correction): Stage[] => {
  const rest = stages.filter(s => s.stage !== 'adjust')
  return [...rest.slice(0, -1), { stage: 'adjust', ...c }, ...rest.slice(-1)]
}

export const sameCorrection = (a: Correction, b: Correction) => a.brightness === b.brightness && a.warmth === b.warmth && a.tint === b.tint

/** The linear gain of red, green and blue. */
export function gains({ brightness, warmth, tint }: Correction): number[] {
  const g = [2 ** (warmth / 2 + tint / 3), 2 ** (-2 * tint / 3), 2 ** (-warmth / 2 + tint / 3)]
  const k = 2 ** brightness / g.reduce((sum, v, i) => sum + v * LUMA[i], 0)
  return g.map(v => v * k)
}

/** A channel's display value (0..1) after a linear gain: white stays white. Over 1 it rolls off from the knee, under 1 it climbs back to white above a knee that comes down with the gain. */
export function curve(x: number, gain: number): number {
  let y = (x <= 0.04045 ? x / 12.92 : ((x + 0.055) / 1.055) ** 2.4) * gain
  if (gain > 1 && y > KNEE) {
    const top = (gain - KNEE) / (1 - KNEE), u = (y - KNEE) / (1 - KNEE)
    y = KNEE + (1 - KNEE) * u / (1 + (1 - 1 / top) * u)
  }
  if (gain < 1 && y > KNEE * gain * gain) {
    const k = KNEE * gain, u = (y / gain - k) / (1 - k), p = gain * (1 - k) / (1 - k * gain)
    y = k * gain + (1 - k * gain) * p * u / (1 - (1 - p) * u)
  }
  return y <= 0.0031308 ? y * 12.92 : 1.055 * y ** (1 / 2.4) - 0.055
}

/** The display value a gain turned into `y` (the curve only rises, so halving finds it); 1 for a value the gain could not have made. */
function before(y: number, gain: number): number {
  let lo = 0, hi = 1
  for (let i = 0; i < 24; i++) { const m = (lo + hi) / 2; if (curve(m, gain) < y) lo = m; else hi = m }
  return (lo + hi) / 2
}

/** Per channel, the table that turns a picture made with `from` into what `to` will make: the first correction is taken back before the other is laid on. */
export function previewTables(from: Correction, to: Correction, points = 129): number[][] {
  const a = gains(from), b = gains(to)
  return a.map((g, c) => Array.from({ length: points }, (_, i) => curve(before(i / (points - 1), g), b[c])))
}
