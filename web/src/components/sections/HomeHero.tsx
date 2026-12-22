import { useRef } from 'react'
import type { ReactNode } from 'react'
import { cosmosField } from '@/assets/backgrounds/cosmos-field'
import { BotanicalBackground } from '@/components/media/BotanicalBackground'
import { MeadowFlora } from '@/components/media/MeadowFlora'
import { Heading } from '@/components/ui/Heading'
import { Text } from '@/components/ui/Text'
import { ImageDropzone } from '@/components/upload/ImageDropzone'

export const HOME_HERO_TITLE_ID = 'home-title'

interface HomeHeroProps {
  /** Receives the image chosen in the upload panel (null when removed). */
  onImageChange?: (file: File | null) => void
  /** Rendered directly under the upload panel (the model selector). */
  uploadFooter?: ReactNode
  /** True while a prediction is running, for the panel's caption. */
  busy?: boolean
}

/**
 * First screen: the meadow photograph fills the viewport, animated foreground
 * flowers grow around the edges, and the title, supporting text and upload
 * panel sit centred on a soft elliptical wash. The flowers are placed around
 * the content block (contentRef) so they never cover it.
 */
export function HomeHero({ onImageChange, uploadFooter, busy }: HomeHeroProps) {
  const contentRef = useRef<HTMLDivElement>(null)

  return (
    // `isolate` keeps the fixed background and the flower layer inside this section's stacking context.
    <section aria-labelledby={HOME_HERO_TITLE_ID} className="relative isolate">
      <BotanicalBackground scene={cosmosField} overlay="center" haze drift priority />
      <MeadowFlora exclusionRef={contentRef} />

      <div
        ref={contentRef}
        className="mx-auto flex min-h-[calc(100dvh-var(--header-height))] w-full max-w-[1400px] flex-col items-center justify-center px-5 pt-6 pb-10 text-center sm:px-8 md:pt-8 md:pb-14 [@media(max-height:760px)]:pb-8"
      >
        {/* 9em keeps the title on two balanced lines at every size. */}
        <Heading as="h1" id={HOME_HERO_TITLE_ID} size="hero" className="max-w-[9em]">
          Flower Species Classifier
        </Heading>

        {/* Hyphenated compounds never break at their hyphen. */}
        <Text variant="lede" className="mt-5 max-w-[38ch] md:mt-6">
          A <span className="whitespace-nowrap">multi-stage</span> deep learning system for flower
          recognition, <span className="whitespace-nowrap">unknown-flower</span> rejection, and{' '}
          <span className="whitespace-nowrap">open-set</span> evaluation.
        </Text>

        <ImageDropzone
          onFileChange={onImageChange}
          busy={busy}
          className="mt-8 md:mt-10 [@media(max-height:760px)]:mt-6"
        />

        {/* A child of contentRef, so MeadowFlora keeps the flowers clear of it. */}
        {uploadFooter ? <div className="mt-4 flex w-full max-w-xl justify-center">{uploadFooter}</div> : null}
      </div>
    </section>
  )
}
