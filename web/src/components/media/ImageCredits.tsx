import { cn } from '@/lib/cn'
import { IMAGE_CREDITS } from '@/lib/image-credits'
import type { MediaCredit } from './botanical-types'

const linkClass =
  'underline decoration-line-strong underline-offset-4 transition-colors duration-300 hover:text-accent-strong hover:decoration-accent'

function CreditLine({ credit }: { credit: MediaCredit }) {
  return (
    <>
      <a href={credit.sourceUrl} target="_blank" rel="noopener noreferrer" className={linkClass}>
        “{credit.title}”
        <span className="sr-only"> (opens in a new tab)</span>
      </a>{' '}
      by {credit.author},{' '}
      <a href={credit.licenceUrl} target="_blank" rel="noopener noreferrer" className={linkClass}>
        {credit.licence}
        <span className="sr-only"> (opens in a new tab)</span>
      </a>
      ; {credit.changes}.
    </>
  )
}

/**
 * Image attribution for the footer: a native disclosure listing every image
 * with title, author, source, licence and the changes made.
 */
export function ImageCredits({ className }: { className?: string }) {
  return (
    <details className={cn('group text-xs leading-relaxed text-ink-soft', className)}>
      <summary className="inline-flex min-h-11 cursor-pointer list-none items-center gap-1.5 font-medium text-ink-soft transition-colors duration-200 hover:text-ink [&::-webkit-details-marker]:hidden">
        Image credits and licences
        <span aria-hidden="true" className="transition-transform duration-200 group-open:rotate-90">
          ›
        </span>
      </summary>
      <p className="mt-1">
        Not covered by the code’s MIT License. The flower cut-outs are adaptations and keep their source licence.
      </p>
      <ul className="mt-3 space-y-2">
        {IMAGE_CREDITS.map(({ role, credit }) => (
          <li key={credit.sourceUrl}>
            <span className="text-ink-muted">{role}: </span>
            <CreditLine credit={credit} />
          </li>
        ))}
      </ul>
    </details>
  )
}
