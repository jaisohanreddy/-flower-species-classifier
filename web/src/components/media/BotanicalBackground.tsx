import { useEffect, useRef, useState } from 'react'
import type { CSSProperties } from 'react'
import { cn } from '@/lib/cn'
import { useMediaQuery } from '@/hooks/useMediaQuery'
import { usePrefersReducedMotion } from '@/hooks/usePrefersReducedMotion'
import type { BotanicalScene } from './botanical-types'

/**
 * Phones, and portrait screens up to 1200px wide (portrait tablets), get the
 * portrait still and never video. Mirrored by .botanical-portrait-only /
 * .botanical-landscape-only and the object-position rules in index.css.
 */
const PORTRAIT_QUERY = '(max-width: 47.99rem), (max-width: 74.99rem) and (orientation: portrait)'

interface BotanicalBackgroundProps {
  scene: BotanicalScene
  /**
   * fixed: fills the viewport behind the parent section, which must create a
   * stacking context (for example `relative isolate`). Content after the
   * parent needs an opaque, positioned background to cover it.
   * contained: fills the nearest positioned ancestor and scrolls with it.
   */
  attachment?: 'fixed' | 'contained'
  /**
   * Readability wash in the page colour: soft (text on the left), center
   * (centred text, meadow visible around it), strong (all over) or none.
   */
  overlay?: 'none' | 'soft' | 'center' | 'strong'
  /** Atmospheric haze in the page colour across the top of the frame. */
  haze?: boolean
  /** Slow push-in on the still image (CSS only; off with reduced motion or video). */
  drift?: boolean
  /** Set for the largest above-the-fold background (the LCP image). */
  priority?: boolean
  className?: string
}

/**
 * Full-bleed botanical photography or footage behind page content.
 * Decorative: hidden from assistive technology. No JavaScript animation
 * loops; motion is CSS transforms or native video playback only.
 */
export function BotanicalBackground({
  scene,
  attachment = 'fixed',
  overlay = 'soft',
  haze = true,
  drift = false,
  priority = false,
  className,
}: BotanicalBackgroundProps) {
  const rootRef = useRef<HTMLDivElement>(null)
  const imageRef = useRef<HTMLImageElement>(null)
  const videoRef = useRef<HTMLVideoElement>(null)
  const [imageLoaded, setImageLoaded] = useState(false)
  const [active, setActive] = useState(true)
  const [videoAllowed, setVideoAllowed] = useState(false)
  const [videoPlaying, setVideoPlaying] = useState(false)
  const reducedMotion = usePrefersReducedMotion()
  const portrait = useMediaQuery(PORTRAIT_QUERY)

  // A cached image can finish before React attaches onLoad.
  useEffect(() => {
    if (imageRef.current?.complete && imageRef.current.naturalWidth > 0) setImageLoaded(true)
  }, [])

  // Track whether the area this background serves is on screen.
  useEffect(() => {
    const root = rootRef.current
    const target = attachment === 'fixed' ? root?.parentElement : root
    if (!target) return
    const observer = new IntersectionObserver(([entry]) => setActive(Boolean(entry?.isIntersecting)), {
      threshold: 0,
    })
    observer.observe(target)
    return () => observer.disconnect()
  }, [attachment])

  // Video only on landscape and wide screens, without reduced motion or data
  // saving, and only after the page has loaded and the browser is idle.
  const wantsVideo = Boolean(scene.video?.sources.length) && !portrait && !reducedMotion && !saveData()
  // Derived during render, so a settings change removes the video at once.
  const showVideo = wantsVideo && videoAllowed
  useEffect(() => {
    if (!wantsVideo) return
    let cancelled = false
    let idleHandle: number | undefined
    const start = () => {
      idleHandle = whenIdle(() => {
        if (!cancelled) setVideoAllowed(true)
      })
    }
    if (document.readyState === 'complete') start()
    else window.addEventListener('load', start, { once: true })
    return () => {
      cancelled = true
      window.removeEventListener('load', start)
      if (idleHandle !== undefined) cancelIdle(idleHandle)
    }
  }, [wantsVideo])

  // Play only while visible: on screen and the tab in the foreground.
  useEffect(() => {
    const video = videoRef.current
    if (!video || !showVideo) return
    const sync = () => {
      if (active && document.visibilityState === 'visible') void video.play().catch(() => undefined)
      else video.pause()
    }
    sync()
    document.addEventListener('visibilitychange', sync)
    return () => document.removeEventListener('visibilitychange', sync)
  }, [active, showVideo])

  const { image, mobileImage } = scene
  const positions = {
    '--botanical-pos': image.position ?? '50% 50%',
    '--botanical-pos-mobile': mobileImage?.position ?? image.position ?? '50% 50%',
  } as CSSProperties
  const videoVisible = showVideo && videoPlaying
  const showDrift = drift && !videoVisible

  return (
    <div
      ref={rootRef}
      aria-hidden="true"
      data-active={active}
      style={positions}
      className={cn(
        attachment === 'fixed' ? 'fixed inset-0' : 'absolute inset-0',
        '-z-10 overflow-hidden bg-mist',
        // A fixed layer is still composited when its section is off screen.
        attachment === 'fixed' && !active && 'invisible',
        className,
      )}
    >
      {/* Blurred previews, art-directed like the image, until it loads. */}
      {mobileImage ? (
        <div
          className="botanical-placeholder botanical-portrait-only"
          style={{ backgroundImage: `url("${mobileImage.placeholder}")` }}
        />
      ) : null}
      <div
        className={cn('botanical-placeholder', mobileImage && 'botanical-landscape-only')}
        style={{ backgroundImage: `url("${image.placeholder}")` }}
      />

      <picture>
        {mobileImage ? (
          <>
            <source media={PORTRAIT_QUERY} type="image/avif" srcSet={mobileImage.avif} sizes="100vw" />
            <source media={PORTRAIT_QUERY} type="image/webp" srcSet={mobileImage.webp} sizes="100vw" />
            <source media={PORTRAIT_QUERY} type="image/jpeg" srcSet={mobileImage.jpg} sizes="100vw" />
          </>
        ) : null}
        <source type="image/avif" srcSet={image.avif} sizes="100vw" />
        <source type="image/webp" srcSet={image.webp} sizes="100vw" />
        <img
          ref={imageRef}
          src={image.fallback}
          srcSet={image.jpg}
          sizes="100vw"
          width={image.width}
          height={image.height}
          alt=""
          decoding="async"
          loading={priority ? 'eager' : 'lazy'}
          fetchPriority={priority ? 'high' : 'auto'}
          onLoad={() => setImageLoaded(true)}
          className={cn(
            // object-position comes from .botanical-image (portrait or landscape crop).
            'botanical-media botanical-image absolute inset-0 size-full object-cover',
            'transition-opacity duration-700 ease-out-soft',
            imageLoaded ? 'opacity-100' : 'opacity-0',
            showDrift && 'botanical-drift',
          )}
        />
      </picture>

      {showVideo && scene.video ? (
        <video
          ref={videoRef}
          className={cn(
            'botanical-media absolute inset-0 size-full object-cover object-[var(--botanical-pos)]',
            'transition-opacity duration-1000 ease-out-soft',
            videoVisible ? 'opacity-100' : 'opacity-0',
          )}
          muted
          loop
          playsInline
          preload="auto"
          disablePictureInPicture
          onLoadStart={() => setVideoPlaying(false)}
          onPlaying={() => setVideoPlaying(true)}
        >
          {scene.video.sources.map((source) => (
            <source key={source.src} src={source.src} type={source.type} />
          ))}
        </video>
      ) : null}

      {haze ? <div className="botanical-haze absolute inset-0" /> : null}
      {overlay !== 'none' ? <div className={cn('absolute inset-0', `botanical-overlay-${overlay}`)} /> : null}
    </div>
  )
}

function saveData(): boolean {
  const connection = (navigator as Navigator & { connection?: { saveData?: boolean; effectiveType?: string } })
    .connection
  return Boolean(connection?.saveData) || /(^|-)2g$/.test(connection?.effectiveType ?? '')
}

// Safari lacks requestIdleCallback; fall back to a short timeout.
const hasIdleCallback = typeof window !== 'undefined' && typeof window.requestIdleCallback === 'function'

function whenIdle(callback: () => void): number {
  return hasIdleCallback ? window.requestIdleCallback(callback, { timeout: 3000 }) : setTimeout(callback, 1500)
}

function cancelIdle(handle: number): void {
  if (hasIdleCallback) window.cancelIdleCallback(handle)
  else clearTimeout(handle)
}
