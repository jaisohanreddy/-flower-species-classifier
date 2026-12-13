import type { ComponentPropsWithoutRef } from 'react'
import { cn } from '@/lib/cn'

type SectionSpacing = 'default' | 'tight' | 'loose'

const spacing: Record<SectionSpacing, string> = {
  tight: 'py-12 md:py-16',
  default: 'py-16 md:py-24',
  loose: 'py-24 md:py-36',
}

interface SectionProps extends ComponentPropsWithoutRef<'section'> {
  spacing?: SectionSpacing
  /** Draw a hairline above the section to separate it from the previous one. */
  divided?: boolean
}

/**
 * Vertical rhythm for page sections. Give it an `id` to make it a link
 * target; the sticky header offset is handled globally (scroll-padding-top).
 */
export function Section({ spacing: size = 'default', divided, className, ...props }: SectionProps) {
  return (
    <section
      className={cn(spacing[size], divided && 'border-t border-line', className)}
      {...props}
    />
  )
}
