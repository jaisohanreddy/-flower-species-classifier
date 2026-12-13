import type { CodeExcerpt as Excerpt } from '@/content/research'
import { REPOSITORY_URL } from '@/lib/site'

interface CodeExcerptProps {
  excerpt: Excerpt
  /** What the excerpt shows, in one sentence. */
  caption: string
}

/** A verbatim excerpt from the repository, with file, line range and a link. */
export function CodeExcerpt({ excerpt, caption }: CodeExcerptProps) {
  const [from, to] = excerpt.lines
  const href = `${REPOSITORY_URL}/blob/main/${excerpt.path}#L${from}-L${to}`
  return (
    <figure className="min-w-0">
      <figcaption className="type-small mb-2 text-ink-soft">{caption}</figcaption>
      <div className="overflow-hidden rounded-surface border border-line bg-mist/70">
        <div className="flex items-center justify-between gap-3 border-b border-line px-4 py-2">
          <a
            href={href}
            target="_blank"
            rel="noopener noreferrer"
            className="font-mono text-xs text-ink-soft underline decoration-line-strong underline-offset-4 transition-colors duration-200 hover:text-accent-strong hover:decoration-accent"
          >
            {excerpt.path}
            <span className="sr-only"> (opens in a new tab)</span>
          </a>
          <span className="font-mono text-xs text-ink-muted">
            lines {from}–{to}
          </span>
        </div>
        <pre className="overflow-x-auto px-4 py-3 font-mono text-[0.8125rem] leading-relaxed text-ink" tabIndex={0}>
          <code>{excerpt.code}</code>
        </pre>
      </div>
    </figure>
  )
}
