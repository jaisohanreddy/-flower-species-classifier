import { useEffect, useRef, useState } from 'react'
import type { RefObject } from 'react'
import { FLOWER_HEADS } from '@/assets/meadow-flowers'
import { useMediaQuery } from '@/hooks/useMediaQuery'
import { usePrefersReducedMotion } from '@/hooks/usePrefersReducedMotion'
import { layoutMeadow, type MeadowProfile, type PlacedFlower, type Rect } from './meadow-layout'
import { MeadowMotion } from './meadow-motion'

interface MeadowFloraProps {
  /**
   * Element whose children must stay unobstructed (heading, supporting text,
   * upload panel). Flowers are placed around the union of their boxes.
   */
  exclusionRef: RefObject<HTMLElement | null>
}

const FINE_POINTER = '(hover: hover) and (pointer: fine)'

function profileFor(width: number): MeadowProfile {
  if (width >= 1024) return 'desktop'
  if (width >= 768) return 'tablet'
  return 'mobile'
}

/**
 * Foreground flowers layered over the meadow photograph. Decorative:
 * hidden from assistive technology and never receives pointer events, so it
 * cannot interfere with the heading, navigation or upload panel. The parent
 * section must be `relative isolate`; this layer sits between the background
 * (z -10) and the content.
 */
export function MeadowFlora({ exclusionRef }: MeadowFloraProps) {
  const layerRef = useRef<HTMLDivElement>(null)
  const flowerRefs = useRef<(HTMLDivElement | null)[]>([])
  const headRefs = useRef<(HTMLDivElement | null)[]>([])
  const [layout, setLayout] = useState<PlacedFlower[]>([])
  const reducedMotion = usePrefersReducedMotion()
  const finePointer = useMediaQuery(FINE_POINTER)

  // Layout: measured on mount and whenever the layer or protected content resizes.
  useEffect(() => {
    const layer = layerRef.current
    if (!layer) return
    let timer: number | undefined
    let lastKey = ''

    const measure = () => {
      const box = layer.getBoundingClientRect()
      let exclusion: Rect | null = null
      const host = exclusionRef.current
      if (host) {
        for (const child of Array.from(host.children)) {
          const r = child.getBoundingClientRect()
          if (r.width === 0 || r.height === 0) continue
          exclusion = exclusion
            ? { left: Math.min(exclusion.left, r.left), top: Math.min(exclusion.top, r.top), right: Math.max(exclusion.right, r.right), bottom: Math.max(exclusion.bottom, r.bottom) }
            : { left: r.left, top: r.top, right: r.right, bottom: r.bottom }
        }
        if (exclusion) {
          exclusion = { left: exclusion.left - box.left, top: exclusion.top - box.top, right: exclusion.right - box.left, bottom: exclusion.bottom - box.top }
        }
      }
      const key = [box.width, box.height, exclusion?.left, exclusion?.top, exclusion?.right, exclusion?.bottom].map((v) => Math.round(v ?? 0)).join(',')
      if (key === lastKey) return
      lastKey = key
      setLayout(layoutMeadow({ width: box.width, height: box.height, exclusion, profile: profileFor(box.width), heads: FLOWER_HEADS }))
    }

    const schedule = () => {
      window.clearTimeout(timer)
      timer = window.setTimeout(measure, 120)
    }
    const first = requestAnimationFrame(measure)
    const observer = new ResizeObserver(schedule)
    observer.observe(layer)
    if (exclusionRef.current) {
      for (const child of Array.from(exclusionRef.current.children)) observer.observe(child)
    }
    // Web fonts change the heading's size once they load.
    void document.fonts?.ready.then(schedule)
    return () => {
      cancelAnimationFrame(first)
      window.clearTimeout(timer)
      observer.disconnect()
    }
  }, [exclusionRef])

  // Motion: only with motion allowed, and only while visible.
  useEffect(() => {
    const layer = layerRef.current
    if (!layer || reducedMotion || layout.length === 0) return
    const nodes = layout.flatMap((flower, i) => {
      const el = flowerRefs.current[i]
      const headEl = headRefs.current[i]
      return el && headEl ? [{ flower, el, headEl }] : []
    })
    const motion = new MeadowMotion(layer, nodes, { interactive: finePointer, frameSkip: finePointer ? 1 : 2 })

    let onScreen = true
    const sync = () => {
      if (onScreen && document.visibilityState === 'visible') motion.start()
      else motion.stop()
    }
    const observer = new IntersectionObserver(([entry]) => {
      onScreen = Boolean(entry?.isIntersecting)
      sync()
    })
    observer.observe(layer)
    document.addEventListener('visibilitychange', sync)
    sync()

    return () => {
      observer.disconnect()
      document.removeEventListener('visibilitychange', sync)
      motion.destroy()
      // Return every flower to its resting pose.
      for (const { flower, el, headEl } of nodes) {
        el.style.transform = ''
        headEl.style.transform = `rotate(${flower.tilt}deg)`
      }
    }
  }, [layout, reducedMotion, finePointer])

  return (
    <div ref={layerRef} aria-hidden="true" className="meadow-flora" data-flowers={layout.length}>
      {layout.map((f, i) => {
        const anchorX = f.mirror ? 1 - f.head.anchor.x : f.head.anchor.x
        return (
          <div
            key={f.key}
            ref={(el) => {
              flowerRefs.current[i] = el
            }}
            className={`meadow-flower meadow-${f.tier}`}
            data-head={f.head.id}
            style={{ left: f.baseX, top: f.baseY }}
          >
            <svg className="meadow-stem" width="1" height="1" overflow="visible" focusable="false">
              <path d={f.stem.d} fill="none" stroke="var(--meadow-stem)" strokeWidth={f.stem.width} strokeLinecap="round" />
              {f.leaves.map((leaf, j) =>
                leaf.fill ? (
                  <path key={j} d={leaf.d} fill="var(--meadow-leaf)" />
                ) : (
                  <path key={j} d={leaf.d} fill="none" stroke="var(--meadow-leaf)" strokeWidth={leaf.width} strokeLinecap="round" />
                ),
              )}
            </svg>
            <div
              ref={(el) => {
                headRefs.current[i] = el
              }}
              className="meadow-head"
              style={{ left: f.tipX, top: f.tipY, transform: `rotate(${f.tilt}deg)` }}
            >
              <img
                src={f.head.src}
                alt=""
                draggable={false}
                decoding="async"
                fetchPriority="low"
                width={Math.round(f.width)}
                height={Math.round(f.height)}
                style={{
                  width: f.width,
                  height: f.height,
                  left: -anchorX * f.width,
                  top: -f.head.anchor.y * f.height,
                  transform: f.mirror ? 'scaleX(-1)' : undefined,
                  filter: `${f.head.tone} brightness(${f.brightness.toFixed(3)})`,
                }}
              />
            </div>
          </div>
        )
      })}
    </div>
  )
}
