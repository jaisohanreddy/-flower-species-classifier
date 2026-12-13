/**
 * Placement of the interactive meadow's foreground flowers.
 *
 * Pure and deterministic (seeded), so a given viewport always gets the same
 * arrangement. No DOM access: callers pass the layer size and the rectangle
 * that must stay clear (heading, supporting text and upload panel).
 */
import type { FlowerHead, FlowerKind } from '@/assets/meadow-flowers'

export type MeadowProfile = 'desktop' | 'tablet' | 'mobile'
export type DepthTier = 'far' | 'mid' | 'near'

export interface Rect {
  left: number
  top: number
  right: number
  bottom: number
}

export interface PlacedFlower {
  key: string
  head: FlowerHead
  tier: DepthTier
  /** Stem base in layer coordinates (just below the bottom edge). */
  baseX: number
  baseY: number
  /** Stem tip relative to the base (negative y is up). */
  tipX: number
  tipY: number
  /** Rest position of the head's anchor in layer coordinates. */
  headX: number
  headY: number
  /** Rendered head width and height in px. */
  width: number
  height: number
  /** Centre and covering radius of the head image at rest (layer coordinates). */
  centreX: number
  centreY: number
  radius: number
  mirror: boolean
  /** Resting tilt of the head in degrees. */
  tilt: number
  brightness: number
  stem: { d: string; width: number }
  leaves: { d: string; width: number; fill: boolean }[]
  motion: {
    /** Ambient sway: two slow oscillators (rad/s), phases, amplitude (deg). */
    w1: number
    w2: number
    p1: number
    p2: number
    amp: number
    /** Independent head movement (rad/s, phase, deg). */
    hw: number
    hp: number
    hamp: number
    /** Spring constants: stiffness (1/s^2) and damping (1/s). */
    k: number
    c: number
    /**
     * Largest bend (deg) this flower may reach. Derived from its distance to
     * the protected content, so a swaying head can never reach it.
     */
    limit: number
  }
}

interface ProfileConfig {
  count: number
  sizes: Record<DepthTier, [number, number]>
  /** Highest head position as a fraction of the layer height. */
  topFraction: number
  maxNigella: number
}

const PROFILES: Record<MeadowProfile, ProfileConfig> = {
  desktop: { count: 24, sizes: { far: [46, 62], mid: [70, 92], near: [100, 134] }, topFraction: 0.42, maxNigella: 2 },
  tablet: { count: 12, sizes: { far: [42, 54], mid: [60, 78], near: [86, 110] }, topFraction: 0.5, maxNigella: 1 },
  mobile: { count: 7, sizes: { far: [38, 46], mid: [48, 60], near: [62, 78] }, topFraction: 0.55, maxNigella: 1 },
}

/** Clear space kept around the protected content, in px. */
const CLEARANCE = 28
const DEG_TO_RAD = Math.PI / 180

function mulberry32(seed: number) {
  let t = seed >>> 0
  return () => {
    t += 0x6d2b79f5
    let r = Math.imul(t ^ (t >>> 15), 1 | t)
    r ^= r + Math.imul(r ^ (r >>> 7), 61 | r)
    return ((r ^ (r >>> 14)) >>> 0) / 4294967296
  }
}

const between = (rnd: () => number, [lo, hi]: [number, number]) => lo + (hi - lo) * rnd()

function distanceToRect(x: number, y: number, r: Rect) {
  const dx = Math.max(r.left - x, 0, x - r.right)
  const dy = Math.max(r.top - y, 0, y - r.bottom)
  return Math.hypot(dx, dy)
}

function pickHead(rnd: () => number, heads: readonly FlowerHead[], avoid: Set<string>, nigellaLeft: number) {
  const pool = heads.filter((h) => !avoid.has(h.id) && (h.kind !== 'nigella' || nigellaLeft > 0))
  const usable = pool.length ? pool : heads.filter((h) => h.kind !== 'nigella')
  const total = usable.reduce((s, h) => s + h.weight, 0)
  let r = rnd() * total
  for (const h of usable) {
    r -= h.weight
    if (r <= 0) return h
  }
  return usable[usable.length - 1]!
}

/** Organic stem and leaves, drawn relative to the stem base (0, 0). */
function drawStem(rnd: () => number, kind: FlowerKind, tipX: number, tipY: number, size: number, tier: DepthTier) {
  const L = -tipY
  const bow = (rnd() - 0.5) * size * 0.35
  const c1x = tipX * 0.1 + bow
  const c2x = tipX * 0.75 + bow * 0.4
  const width = Math.max(1.4, size / (kind === 'scabious' ? 40 : 46))
  const d = `M0 0 C${c1x.toFixed(1)} ${(-L * 0.38).toFixed(1)} ${c2x.toFixed(1)} ${(-L * 0.78).toFixed(1)} ${tipX.toFixed(1)} ${tipY.toFixed(1)}`

  // Point on the stem curve at parameter t (cubic Bezier).
  const at = (t: number) => {
    const u = 1 - t
    const x = 3 * u * u * t * c1x + 3 * u * t * t * c2x + t * t * t * tipX
    const y = 3 * u * u * t * (-L * 0.38) + 3 * u * t * t * (-L * 0.78) + t * t * t * tipY
    return { x, y }
  }

  const leaves: PlacedFlower['leaves'] = []
  const pairs = tier === 'far' ? 2 : kind === 'scabious' ? 2 : 4
  for (let i = 0; i < pairs; i++) {
    const t = 0.18 + i * (kind === 'scabious' ? 0.2 : 0.13) + rnd() * 0.05
    const { x, y } = at(t)
    for (const side of [-1, 1]) {
      if (rnd() < 0.2) continue
      const len = size * (kind === 'scabious' ? 0.42 + rnd() * 0.2 : 0.3 + rnd() * 0.24)
      const ex = x + side * len
      const ey = y - len * (0.28 + rnd() * 0.36)
      if (kind === 'scabious') {
        // Narrow lance-shaped leaf.
        const mx = x + side * len * 0.5
        const my = y - len * 0.22
        const w = len * 0.11
        leaves.push({
          d: `M${x.toFixed(1)} ${y.toFixed(1)} Q${(mx - w).toFixed(1)} ${(my - w * 2).toFixed(1)} ${ex.toFixed(1)} ${ey.toFixed(1)} Q${(mx + w).toFixed(1)} ${(my + w).toFixed(1)} ${x.toFixed(1)} ${y.toFixed(1)}Z`,
          width: 0,
          fill: true,
        })
      } else {
        // Thread-like, forked cosmos and nigella foliage.
        leaves.push({
          d: `M${x.toFixed(1)} ${y.toFixed(1)} Q${(x + side * len * 0.5).toFixed(1)} ${(y - len * 0.04).toFixed(1)} ${ex.toFixed(1)} ${ey.toFixed(1)}`,
          width: width * 0.42,
          fill: false,
        })
        for (const f of [0.42, 0.72]) {
          const fx = x + side * len * f
          const fy = y - len * 0.06 * f - len * 0.1 * f
          leaves.push({
            d: `M${fx.toFixed(1)} ${fy.toFixed(1)} q${(side * len * 0.12).toFixed(1)} ${(-len * 0.22).toFixed(1)} ${(side * len * 0.05).toFixed(1)} ${(-len * 0.36).toFixed(1)}`,
            width: width * 0.3,
            fill: false,
          })
        }
      }
    }
  }
  return { stem: { d, width }, leaves }
}

export interface LayoutInput {
  width: number
  height: number
  /** Area to keep clear, in layer coordinates. */
  exclusion: Rect | null
  profile: MeadowProfile
  heads: readonly FlowerHead[]
  seed?: number
}

export function layoutMeadow({ width, height, exclusion, profile, heads, seed = 20261213 }: LayoutInput): PlacedFlower[] {
  if (width < 200 || height < 200 || heads.length === 0) return []
  const cfg = PROFILES[profile]
  const rnd = mulberry32(seed + Math.round(width) * 7 + Math.round(height) * 13)
  const scale = Math.min(1.3, Math.max(0.8, height / 900))
  const keepOut = exclusion
    ? { left: exclusion.left - CLEARANCE, top: exclusion.top - CLEARANCE, right: exclusion.right + CLEARANCE, bottom: exclusion.bottom + CLEARANCE }
    : null

  // Heads never rise above the protected block's top on narrow screens.
  const yTop = Math.max(height * cfg.topFraction, keepOut && profile === 'mobile' ? keepOut.bottom : 0)
  const placed: PlacedFlower[] = []
  let nigellaLeft = cfg.maxNigella

  for (let attempt = 0; attempt < 900 && placed.length < cfg.count; attempt++) {
    const hx = -0.02 * width + rnd() * width * 1.04
    const depth = Math.sqrt(rnd())
    const hy = yTop + (height - yTop) * depth
    const tier: DepthTier = depth < 0.4 ? 'far' : depth < 0.74 ? 'mid' : 'near'
    const w = between(rnd, cfg.sizes[tier]) * scale

    // Heads already growing nearby, so the same head is not repeated side by side.
    const nearbyHeads = new Set<string>()
    for (const p of placed) {
      if (Math.hypot(p.headX - hx, p.headY - hy) < (p.width + w) * 1.3) nearbyHeads.add(p.head.id)
    }
    const head = pickHead(rnd, heads, nearbyHeads, nigellaLeft)
    const h = w * (head.height / head.width)
    const mirror = rnd() < 0.5
    const ax = mirror ? 1 - head.anchor.x : head.anchor.x
    // Footprint of the head image: its centre and a radius covering any tilt.
    const cx = hx + (0.5 - ax) * w
    const cy = hy + (0.5 - head.anchor.y) * h
    // Full image diagonal, plus the swing of its centre when the head turns
    // about the stem attachment point (up to about 25 degrees).
    const radius = 0.5 * Math.hypot(w, h) + Math.hypot(cx - hx, cy - hy) * Math.sin(25 * DEG_TO_RAD)
    const baseY = height + 24
    const stemLength = baseY - hy

    let limit = 16
    if (keepOut) {
      const gap = distanceToRect(cx, cy, keepOut) - radius
      if (gap < stemLength * Math.sin(3 * DEG_TO_RAD)) continue
      // Sideways swing of the head is about stemLength * sin(angle).
      limit = Math.min(16, Math.asin(Math.min(1, gap / stemLength)) / DEG_TO_RAD)
    }
    if (cy - radius < yTop - h * 0.5) continue
    // Natural spacing: allow light overlap, reject crowding.
    let crowded = false
    for (const p of placed) {
      const d = Math.hypot(p.centreX - cx, p.centreY - cy)
      if (d < (p.radius + radius) * 0.62) { crowded = true; break }
    }
    if (crowded) continue

    if (head.kind === 'nigella') nigellaLeft -= 1
    const lean = (rnd() - 0.5) * w * 0.7
    const baseX = hx - lean
    const tipX = lean
    const tipY = hy - baseY
    const { stem, leaves } = drawStem(rnd, head.kind, tipX, tipY, w, tier)
    const near = tier === 'near'
    const k = near ? 24 + rnd() * 8 : tier === 'mid' ? 32 + rnd() * 8 : 42 + rnd() * 10

    placed.push({
      key: `${head.id}-${placed.length}`,
      head,
      tier,
      baseX,
      baseY,
      tipX,
      tipY,
      headX: hx,
      headY: hy,
      width: w,
      height: h,
      centreX: cx,
      centreY: cy,
      radius,
      mirror,
      tilt: (rnd() - 0.5) * 22 + lean * 0.08,
      brightness: 0.95 + rnd() * 0.1,
      stem,
      leaves,
      motion: {
        w1: 2 * Math.PI * (0.11 + rnd() * 0.1),
        w2: 2 * Math.PI * (0.27 + rnd() * 0.2),
        p1: rnd() * Math.PI * 2,
        p2: rnd() * Math.PI * 2,
        amp: (near ? 1.1 : 1.5) + rnd() * 0.8,
        hw: 2 * Math.PI * (0.22 + rnd() * 0.2),
        hp: rnd() * Math.PI * 2,
        hamp: 0.6 + rnd() * 0.9,
        k,
        // Slightly under-damped: a soft settle without visible bouncing.
        c: 2 * Math.sqrt(k) * 0.62,
        limit,
      },
    })
  }

  // Paint far flowers first so nearer ones overlap them.
  return placed.sort((a, b) => a.headY - b.headY)
}
