// A crop is a box (fractions) of the frame after turning the picture about its centre by `angle` degrees, positive anticlockwise. It may show no blank corner.
import type { CropBox } from './api'

/** Whether all four corners of `box` come from within the picture. */
export function inside(box: CropBox, angle: number, width: number, height: number): boolean {
  const c = Math.cos((angle * Math.PI) / 180), s = Math.sin((angle * Math.PI) / 180)
  const [l, t, r, b] = box
  return [[l, t], [r, t], [l, b], [r, b]].every(([x, y]) => {
    const dx = (x! - 0.5) * width, dy = (y! - 0.5) * height
    const u = (c * dx - s * dy) / width + 0.5, v = (s * dx + c * dy) / height + 0.5
    return u >= -5e-4 && u <= 1.0005 && v >= -5e-4 && v <= 1.0005
  })
}

/** `box` shrunk (the shape kept) only as far as it takes to fit the picture turned by `angle`: about its middle, which moves towards the picture's when a box
 * near a corner would not fit otherwise. The server checks the same thing (crops.inside), a little more loosely. */
export function fitBox(box: CropBox, angle: number, width: number, height: number): CropBox {
  if (inside(box, angle, width, height)) return box
  const [l, t, r, b] = box
  const cx = (l + r) / 2, cy = (t + b) / 2
  const at = (k: number, x = cx, y = cy): CropBox => [x - ((r - l) / 2) * k, y - ((b - t) / 2) * k, x + ((r - l) / 2) * k, y + ((b - t) / 2) * k]
  // a box near a corner may have its middle outside the turned picture: then it is drawn towards the centre first
  let x = cx, y = cy
  while (!inside(at(0.2, x, y), angle, width, height) && Math.hypot(x - 0.5, y - 0.5) > 1e-3) { x = 0.5 + (x - 0.5) * 0.9; y = 0.5 + (y - 0.5) * 0.9 }
  let low = 0.05, high = 1
  for (let i = 0; i < 20; i++) {
    const mid = (low + high) / 2
    if (inside(at(mid, x, y), angle, width, height)) low = mid
    else high = mid
  }
  return at(low, x, y)
}
