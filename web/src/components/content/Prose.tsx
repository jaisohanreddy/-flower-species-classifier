import type { ComponentPropsWithoutRef } from 'react'
import { cn } from '@/lib/cn'

/**
 * Long-form text styles for paragraphs, lists, headings and links written as
 * plain elements inside it. Line length is capped for comfortable reading.
 */
export function Prose({ className, ...props }: ComponentPropsWithoutRef<'div'>) {
  return (
    <div
      className={cn(
        'max-w-[65ch] text-base leading-relaxed text-ink-soft',
        '[&_p+p]:mt-5 [&_p]:leading-relaxed',
        '[&_h2]:mt-14 [&_h2]:mb-4 [&_h2]:type-display-sm',
        '[&_h3]:mt-10 [&_h3]:mb-3 [&_h3]:text-lg [&_h3]:font-semibold',
        '[&_ul]:mt-5 [&_ul]:list-disc [&_ul]:space-y-2 [&_ul]:pl-5 [&_li]:marker:text-rose',
        '[&_a]:text-accent [&_a]:underline [&_a]:decoration-accent/40 [&_a]:underline-offset-4 [&_a:hover]:text-accent-strong',
        '[&_code]:font-mono [&_code]:text-[0.875em] [&_code]:text-ink',
        '[&_strong]:font-semibold [&_strong]:text-ink',
        className,
      )}
      {...props}
    />
  )
}
