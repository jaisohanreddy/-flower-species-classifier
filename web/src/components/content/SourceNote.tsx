import { repositoryHref } from '@/lib/site'
import { cn } from '@/lib/cn'

interface SourceNoteProps {
  /** Repository-relative paths of the frozen files a figure or table comes from. */
  paths: readonly string[]
  /** Lead-in text, for example "Source" under a figure. */
  label?: string
  className?: string
}

/**
 * Citation line linking to the exact files in the repository. Every research
 * number on the site must carry one.
 */
export function SourceNote({ paths, label = 'Source', className }: SourceNoteProps) {
  return (
    <p className={cn('text-xs leading-relaxed text-ink-muted', className)}>
      {label}:{' '}
      {paths.map((path, index) => (
        <span key={path}>
          {index > 0 ? ', ' : null}
          <a
            href={repositoryHref(path)}
            target="_blank"
            rel="noopener noreferrer"
            className="font-mono [overflow-wrap:anywhere] text-ink-soft underline decoration-line-strong underline-offset-4 transition-colors duration-300 hover:text-accent-strong hover:decoration-accent"
          >
            {path}
            <span className="sr-only"> (opens in a new tab)</span>
          </a>
        </span>
      ))}
    </p>
  )
}
