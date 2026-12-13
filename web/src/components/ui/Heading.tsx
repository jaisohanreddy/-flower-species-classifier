import type { ComponentPropsWithoutRef } from 'react'
import { cn } from '@/lib/cn'

type HeadingLevel = 'h1' | 'h2' | 'h3' | 'h4'
export type HeadingSize = 'hero' | 'xl' | 'lg' | 'md' | 'sm'

const sizes: Record<HeadingSize, string> = {
  hero: 'type-display-hero',
  xl: 'type-display-xl',
  lg: 'type-display-lg',
  md: 'type-display-md',
  sm: 'type-display-sm',
}

interface HeadingProps extends ComponentPropsWithoutRef<'h2'> {
  /** Document level, chosen for the outline (one h1 per page). */
  as?: HeadingLevel
  /** Visual size, independent of level. */
  size?: HeadingSize
}

/**
 * Serif display heading (Bodoni Moda). Level and size are separate so the
 * document outline never dictates the visual scale. For emphasis inside a
 * heading, use <em> (the same family's italic), never another typeface.
 */
export function Heading({ as: Tag = 'h2', size = 'md', className, ...props }: HeadingProps) {
  return <Tag className={cn(sizes[size], className)} {...props} />
}
