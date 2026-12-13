/**
 * Animation engine for the interactive meadow.
 *
 * One requestAnimationFrame loop writes CSS transforms straight to the flower
 * elements: no React state, no layout reads except one bounding rect per
 * frame (taken before any writes). Each flower is a damped spring whose
 * target angle combines:
 *   - ambient sway (two slow oscillators per flower, individual phases),
 *   - travelling breeze gusts that roll across the meadow,
 *   - a bend away from the cursor that falls off with distance.
 * The loop stops whenever the meadow is off screen or the tab is hidden.
 */
import type { PlacedFlower } from './meadow-layout'

export interface FlowerNode {
  flower: PlacedFlower
  /** Whole flower (stem and head), rotated about the stem base. */
  el: HTMLElement
  /** Head wrapper, rotated about the stem tip. */
  headEl: HTMLElement
}

interface MotionOptions {
  /** Respond to a fine pointer (mouse, trackpad, pen with hover). */
  interactive: boolean
  /** Update every Nth frame (2 = about 30 fps on touch devices). */
  frameSkip: number
}

const DEG = Math.PI / 180
const MAX_BEND = 13 // degrees, right beside the cursor
const GUST_PERIOD = 11 // seconds between breeze waves
const GUST_LENGTH = 3.2 // seconds a gust takes to pass one flower
const GUST_STRENGTH = 2.6 // degrees
const IMPULSE = 0.0032 // deg/s added per px/s of pointer speed, at full influence
const MAX_IMPULSE = 55 // deg/s

export class MeadowMotion {
  private readonly layer: HTMLElement
  private readonly nodes: FlowerNode[]
  private readonly opts: MotionOptions
  private readonly angle: Float32Array
  private readonly velocity: Float32Array
  private frame = 0
  private raf = 0
  private last = 0
  private running = false
  private readonly startTime = performance.now()
  private readonly gustSpeed: number
  // Pointer state (client coordinates), updated by listeners, read by the loop.
  private pointer = { x: 0, y: 0, vx: 0, vy: 0, t: 0, active: false }

  constructor(layer: HTMLElement, nodes: FlowerNode[], opts: MotionOptions) {
    this.layer = layer
    this.nodes = nodes
    this.opts = opts
    this.angle = new Float32Array(nodes.length)
    this.velocity = new Float32Array(nodes.length)
    this.gustSpeed = Math.max(500, layer.clientWidth * 0.55)
    if (opts.interactive) {
      window.addEventListener('pointermove', this.onPointerMove, { passive: true })
      window.addEventListener('pointerout', this.onPointerOut, { passive: true })
      window.addEventListener('blur', this.onBlur)
    }
  }

  start() {
    if (this.running || this.nodes.length === 0) return
    this.running = true
    this.last = performance.now()
    this.raf = requestAnimationFrame(this.tick)
  }

  stop() {
    this.running = false
    cancelAnimationFrame(this.raf)
  }

  destroy() {
    this.stop()
    window.removeEventListener('pointermove', this.onPointerMove)
    window.removeEventListener('pointerout', this.onPointerOut)
    window.removeEventListener('blur', this.onBlur)
  }

  private onPointerMove = (event: PointerEvent) => {
    if (event.pointerType === 'touch') return
    const p = this.pointer
    const now = event.timeStamp || performance.now()
    const dt = Math.max(8, now - p.t) / 1000
    if (p.active) {
      // Smoothed velocity, so one jittery event cannot fling the flowers.
      p.vx = p.vx * 0.6 + ((event.clientX - p.x) / dt) * 0.4
      p.vy = p.vy * 0.6 + ((event.clientY - p.y) / dt) * 0.4
    }
    p.x = event.clientX
    p.y = event.clientY
    p.t = now
    p.active = true
  }

  private onPointerOut = (event: PointerEvent) => {
    if (!event.relatedTarget) this.pointer.active = false
  }

  private onBlur = () => {
    this.pointer.active = false
  }

  private tick = (now: number) => {
    if (!this.running) return
    this.raf = requestAnimationFrame(this.tick)
    this.frame++
    if (this.opts.frameSkip > 1 && this.frame % this.opts.frameSkip !== 0) return

    const dt = Math.min(0.05, Math.max(0.001, (now - this.last) / 1000))
    this.last = now
    const t = (now - this.startTime) / 1000

    // Read phase: one rect, before any style writes.
    const p = this.pointer
    let px = 0
    let py = 0
    let pointerOn = false
    if (this.opts.interactive && p.active) {
      const rect = this.layer.getBoundingClientRect()
      px = p.x - rect.left
      py = p.y - rect.top
      pointerOn = true
      // Velocity decays when the pointer rests, so the impulse fades out.
      p.vx *= 0.86
      p.vy *= 0.86
    }

    // Write phase.
    for (let i = 0; i < this.nodes.length; i++) {
      const { flower: f, el, headEl } = this.nodes[i]!
      const m = f.motion
      const ambient = m.amp * (0.7 * Math.sin(t * m.w1 + m.p1) + 0.3 * Math.sin(t * m.w2 + m.p2))

      // Breeze: a soft pulse that reaches each flower according to its x.
      const phase = (((t - f.baseX / this.gustSpeed) % GUST_PERIOD) + GUST_PERIOD) % GUST_PERIOD
      const gust = phase < GUST_LENGTH ? GUST_STRENGTH * Math.sin((Math.PI * phase) / GUST_LENGTH) ** 2 : 0

      let push = 0
      if (pointerOn) {
        const theta = this.angle[i]! * DEG
        const hx = f.baseX + f.tipX * Math.cos(theta) - f.tipY * Math.sin(theta)
        const hy = f.baseY + f.tipX * Math.sin(theta) + f.tipY * Math.cos(theta)
        const dx = hx - px
        const dy = hy - py
        const sigma = f.width * 0.9 + 70
        const d2 = dx * dx + dy * dy
        const influence = Math.exp(-d2 / (2 * sigma * sigma))
        if (influence > 0.002) {
          // Bend away horizontally from the cursor, strongest when beside it.
          push = MAX_BEND * influence * (dx / (Math.sqrt(d2) + 24))
          // Brushing: a gentle, capped impulse along the pointer's motion.
          const kick = Math.max(-MAX_IMPULSE, Math.min(MAX_IMPULSE, p.vx * IMPULSE * influence * 60))
          this.velocity[i] = this.velocity[i]! + kick * dt
        }
      }

      // Damped spring towards the combined target, within this flower's limit
      // (flowers near the content may never swing into it).
      const target = Math.max(-m.limit, Math.min(m.limit, ambient + gust + push))
      const a = m.k * (target - this.angle[i]!) - m.c * this.velocity[i]!
      this.velocity[i] = this.velocity[i]! + a * dt
      this.angle[i] = this.angle[i]! + this.velocity[i]! * dt
      // Hard bound as well, so an impulse overshoot cannot cross the limit.
      if (Math.abs(this.angle[i]!) > m.limit) {
        this.angle[i] = Math.sign(this.angle[i]!) * m.limit
        this.velocity[i] = 0
      }

      const bend = this.angle[i]!
      const headTurn = f.tilt + bend * 0.45 + push * 0.25 + m.hamp * Math.sin(t * m.hw + m.hp)
      el.style.transform = `rotate(${bend.toFixed(2)}deg)`
      headEl.style.transform = `rotate(${headTurn.toFixed(2)}deg)`
    }
  }
}
