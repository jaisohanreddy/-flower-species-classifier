import { cn } from '@/lib/cn'
import type { MediaCredit as Credit } from './botanical-types'

const linkClass =
  'underline decoration-line-strong underline-offset-4 transition-colors duration-300 hover:text-accent-strong hover:decoration-accent'

/** Attribution line for licensed media (title, author, licence, changes). */
export function MediaCredit({ credit, className }: { credit: Credit; className?: string }) {
  return (
    <p className={cn('text-xs leading-relaxed text-ink-muted', className)}>
      Photograph:{' '}
      <a href={credit.sourceUrl} target="_blank" rel="noopener noreferrer" className={linkClass}>
        “{credit.title}”
        <span className="sr-only"> (opens in a new tab)</span>
      </a>{' '}
      by {credit.author},{' '}
      <a href={credit.licenceUrl} target="_blank" rel="noopener noreferrer" className={linkClass}>
        {credit.licence}
        <span className="sr-only"> (opens in a new tab)</span>
      </a>
      , {credit.changes}.
    </p>
  )
}
