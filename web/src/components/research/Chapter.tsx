import type { ReactNode } from 'react'
import { cn } from '@/lib/cn'
import { Heading } from '@/components/ui/Heading'

interface ChapterProps {
  id: string
  title: string
  /** Optional one-line note under the heading. */
  summary?: ReactNode
  children: ReactNode
  first?: boolean
}

/** One linkable page section with a heading and a short summary. */
export function Chapter({ id, title, summary, children, first }: ChapterProps) {
  return (
    <section id={id} aria-labelledby={`${id}-title`} className={cn('scroll-mt-28', first ? 'pb-14' : 'border-t border-line py-14')}>
      <Heading id={`${id}-title`} size="md">
        {title}
      </Heading>
      {summary ? <p className="type-body mt-3 max-w-[64ch]">{summary}</p> : null}
      <div className="mt-8 grid gap-8">{children}</div>
    </section>
  )
}
