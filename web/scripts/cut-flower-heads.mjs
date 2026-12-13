// Reproduces the meadow flower-head cut-outs in src/assets/meadow-flowers/.
// NOT part of the website build. Requires the 'sharp' package (installed in a
// separate folder) and the source photographs listed in src/assets/README.md,
// downloaded as Wikimedia Commons 1920px renditions and saved under the file
// names used in the HEADS table below (src1, src2, src3, src4, src7, src8, src9).
// Output PNGs were then resized to 360px and encoded as WebP (quality 84,
// alpha quality 92).
//
// Usage: node cut-flower-heads.mjs <sourcesDir> <outDir>
// Each head: crop, alpha from a per-source colour key, hole fill, largest
// component, edge colour decontamination, light feather, then the same
// pastel grade used for the meadow photograph (saturation x0.74, shadows lifted).
import { mkdirSync, writeFileSync } from 'node:fs'
import sharp from 'sharp'

const [srcDir, out] = process.argv.slice(2)
mkdirSync(out, { recursive: true })
const smooth = (lo, hi, v) => Math.min(1, Math.max(0, (v - lo) / (hi - lo)))

/** Per-source settings. key(r,g,b) returns foreground likelihood 0..1. */
const HEADS = [
  { id: 'pink-cosmos-front', file: 'src1.jpg', crop: { left: 420, top: 290, width: 1000, height: 880 },
    key: (r, g, b) => smooth(25, 70, Math.min(r, b) - g), keepLargest: true },
  { id: 'pink-cosmos-underside', file: 'src3.jpg', crop: { left: 440, top: 200, width: 860, height: 640 },
    key: (r, g, b) => 1 - smooth(18, 50, b - r), keepLargest: true },
  { id: 'white-cosmos-front', file: 'src7.jpg', crop: { left: 440, top: 120, width: 1110, height: 900 },
    key: (r, g, b) => smooth(85, 140, Math.min(r, g, b)), keepLargest: true },
  // Whiteness: bright and unsaturated, so grey shadowed petals stay but green leaves do not.
  { id: 'white-cosmos-sonata', file: 'src2.jpg', crop: { left: 620, top: 180, width: 1120, height: 1150 },
    key: (r, g, b) => smooth(55, 100, Math.min(r, g, b) - 0.8 * (Math.max(r, g, b) - Math.min(r, g, b))), keepLargest: true, smoothEdges: 1 },
  { id: 'nigella-powder-blue', file: 'src4.jpg', crop: { left: 120, top: 320, width: 1680, height: 900 },
    key: (r, g, b) => smooth(24, 75, Math.max(r, g, b)), keepLargest: false, unmultiplyFromBlack: true },
  { id: 'knautia-lavender-a', file: 'src8.jpg', crop: { left: 360, top: 220, width: 1220, height: 1220 },
    key: (r, g, b) => smooth(22, 70, Math.max(r, g, b)), keepLargest: false, unmultiplyFromBlack: true },
  { id: 'knautia-lavender-b', file: 'src9.jpg', crop: { left: 700, top: 160, width: 920, height: 1200 },
    key: (r, g, b) => smooth(22, 70, Math.max(r, g, b)), keepLargest: false, unmultiplyFromBlack: true },
]

function cutHead(head, data, w, h) {
  const n = w * h
  const a = new Float32Array(n)
  for (let i = 0; i < n; i++) a[i] = head.key(data[i * 3], data[i * 3 + 1], data[i * 3 + 2])
  if (head.core) {
    const { x: cx, y: cy, r } = head.core
    for (let y = Math.max(0, cy - r); y < Math.min(h, cy + r); y++)
      for (let x = Math.max(0, cx - r); x < Math.min(w, cx + r); x++)
        if ((x - cx) ** 2 + (y - cy) ** 2 <= r * r) a[y * w + x] = 1
  }
  // Optional edge smoothing: box-blur the matte, then re-sharpen around 0.5.
  if (head.smoothEdges) {
    const R = head.smoothEdges, tmp = new Float32Array(n)
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
      let s = 0, c = 0
      for (let dx = -R; dx <= R; dx++) { const xx = x + dx; if (xx >= 0 && xx < w) { s += a[y * w + xx]; c++ } }
      tmp[y * w + x] = s / c
    }
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
      let s = 0, c = 0
      for (let dy = -R; dy <= R; dy++) { const yy = y + dy; if (yy >= 0 && yy < h) { s += tmp[yy * w + x]; c++ } }
      a[y * w + x] = smooth(0.3, 0.7, s / c)
    }
  }

  // Hole fill: background reachable from the border stays background;
  // enclosed low-alpha regions (flower centres, sepals) become foreground.
  const bg = new Uint8Array(n)
  const stack = []
  for (let x = 0; x < w; x++) { stack.push(x, (h - 1) * w + x) }
  for (let y = 0; y < h; y++) { stack.push(y * w, y * w + w - 1) }
  while (stack.length) {
    const i = stack.pop()
    if (bg[i] || a[i] > 0.5) continue
    bg[i] = 1
    const x = i % w, y = (i / w) | 0
    if (x > 0) stack.push(i - 1); if (x < w - 1) stack.push(i + 1)
    if (y > 0) stack.push(i - w); if (y < h - 1) stack.push(i + w)
  }
  for (let i = 0; i < n; i++) if (!bg[i] && a[i] <= 0.5) a[i] = 1

  // Keep only the largest connected foreground region (drops bokeh specks).
  if (head.keepLargest) {
    const label = new Int32Array(n).fill(-1)
    let best = -1, bestSize = 0, id = 0
    for (let s = 0; s < n; s++) {
      if (label[s] !== -1 || a[s] <= 0.5) continue
      let size = 0; const q = [s]; label[s] = id
      while (q.length) {
        const i = q.pop(); size++
        const x = i % w, y = (i / w) | 0
        for (const j of [x > 0 ? i - 1 : -1, x < w - 1 ? i + 1 : -1, y > 0 ? i - w : -1, y < h - 1 ? i + w : -1]) {
          if (j >= 0 && label[j] === -1 && a[j] > 0.5) { label[j] = id; q.push(j) }
        }
      }
      if (size > bestSize) { bestSize = size; best = id }
      id++
    }
    // Keep soft edge pixels next to the kept region; drop everything else.
    for (let i = 0; i < n; i++) {
      if (a[i] > 0.5 && label[i] !== best) a[i] = 0
    }
    for (let i = 0; i < n; i++) {
      if (a[i] > 0 && a[i] <= 0.5) {
        const x = i % w, y = (i / w) | 0
        let near = false
        for (let dy = -2; dy <= 2 && !near; dy++) for (let dx = -2; dx <= 2 && !near; dx++) {
          const xx = x + dx, yy = y + dy
          if (xx >= 0 && yy >= 0 && xx < w && yy < h && label[yy * w + xx] === best) near = true
        }
        if (!near) a[i] = 0
      }
    }
  }

  // Colour decontamination at edges: replace edge colours with the average
  // of nearby solid foreground colours (push-pull with a box window).
  const rgb = new Float32Array(n * 3)
  for (let i = 0; i < n * 3; i++) rgb[i] = data[i]
  if (head.unmultiplyFromBlack) {
    for (let i = 0; i < n; i++) if (a[i] > 0.02 && a[i] < 1) for (let c = 0; c < 3; c++) rgb[i * 3 + c] = Math.min(255, data[i * 3 + c] / a[i])
  } else {
    const R = 4
    for (let i = 0; i < n; i++) {
      if (a[i] >= 0.97 || a[i] <= 0) continue
      const x = i % w, y = (i / w) | 0
      let sr = 0, sg = 0, sb = 0, cnt = 0
      for (let dy = -R; dy <= R; dy++) for (let dx = -R; dx <= R; dx++) {
        const xx = x + dx, yy = y + dy
        if (xx < 0 || yy < 0 || xx >= w || yy >= h) continue
        const j = yy * w + xx
        if (a[j] >= 0.97) { sr += data[j * 3]; sg += data[j * 3 + 1]; sb += data[j * 3 + 2]; cnt++ }
      }
      if (cnt) { rgb[i * 3] = sr / cnt; rgb[i * 3 + 1] = sg / cnt; rgb[i * 3 + 2] = sb / cnt }
    }
  }

  const outBuf = Buffer.alloc(n * 4)
  for (let i = 0; i < n; i++) {
    outBuf[i * 4] = rgb[i * 3]; outBuf[i * 4 + 1] = rgb[i * 3 + 1]; outBuf[i * 4 + 2] = rgb[i * 3 + 2]
    outBuf[i * 4 + 3] = Math.round(a[i] * 255)
  }
  return outBuf
}

const report = []
for (const head of HEADS) {
  const { data, info } = await sharp(`${srcDir}/${head.file}`).extract(head.crop).removeAlpha().raw().toBuffer({ resolveWithObject: true })
  const rgba = cutHead(head, data, info.width, info.height)
  // Pastel grade on colour only, then trim to the visible flower and cap size.
  const colour = await sharp(rgba, { raw: { width: info.width, height: info.height, channels: 4 } })
    .removeAlpha().modulate({ saturation: 0.74, brightness: 1.04 }).linear(0.9, 16).raw().toBuffer()
  const alpha = await sharp(rgba, { raw: { width: info.width, height: info.height, channels: 4 } })
    .extractChannel(3).blur(0.6).raw().toBuffer()
  const graded = await sharp(colour, { raw: { width: info.width, height: info.height, channels: 3 } })
    .joinChannel(alpha, { raw: { width: info.width, height: info.height, channels: 1 } })
    .png().toBuffer()
  const trimmed = await sharp(graded).trim({ threshold: 1 }).resize(640, 640, { fit: 'inside', withoutEnlargement: true }).png().toBuffer()
  const webp = await sharp(trimmed).webp({ quality: 82, alphaQuality: 90, effort: 6 }).toBuffer()
  writeFileSync(`${out}/${head.id}.png`, trimmed)
  writeFileSync(`${out}/${head.id}.webp`, webp)
  const m = await sharp(trimmed).metadata()
  report.push(`${head.id.padEnd(30)} ${m.width}x${m.height}  webp ${(webp.length / 1024).toFixed(0)} KB`)
}
console.log(report.join('\n'))
