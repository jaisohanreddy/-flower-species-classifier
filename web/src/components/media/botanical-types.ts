/** Shared types for BotanicalBackground scenes. */

/** One image rendition set: a srcset string per format, plus intrinsic size. */
export interface ImageRendition {
  avif: string
  webp: string
  jpg: string
  /** Fallback src for browsers without srcset support (the JPEG). */
  fallback: string
  width: number
  height: number
  /** Tiny blurred preview (data URI) painted while the full image loads. */
  placeholder: string
  /** CSS object-position for cropping, e.g. "50% 60%". */
  position?: string
}

export interface VideoSource {
  src: string
  type: 'video/webm' | 'video/mp4'
}

export interface MediaCredit {
  title: string
  author: string
  sourceUrl: string
  licence: string
  licenceUrl: string
  /** Changes made to the original, as required by CC BY. */
  changes: string
}

export interface BotanicalScene {
  id: string
  /** Wide image for tablets and desktops. */
  image: ImageRendition
  /** Portrait art-directed image for phones (below the md breakpoint). */
  mobileImage?: ImageRendition
  /**
   * Looping footage for wide screens. Must be authored as a seamless loop
   * (see web/README.md). Phones always get the still image.
   */
  video?: { sources: readonly VideoSource[] }
  credit: MediaCredit
  /** True while the scene uses a stand-in asset that should be replaced. */
  temporary: boolean
}
