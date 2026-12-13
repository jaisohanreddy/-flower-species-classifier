import { cn } from '@/lib/cn'
import { SourceNote } from '@/components/content/SourceNote'
import type { ModelResult } from '@/content/research'

interface ResultBarsProps {
  title: string
  models: readonly ModelResult[]
  /** id of the model to emphasise. */
  highlight?: string
  note?: string
  sources: readonly string[]
}

const pct = (v: number) => `${(v * 100).toFixed(1)}%`

/**
 * Test accuracy as horizontal bars on a 0–100% scale, so bar length is
 * honest. The value and its 95% interval are printed beside each bar.
 */
export function ResultBars({ title, models, highlight, note, sources }: ResultBarsProps) {
  return (
    <figure className="min-w-0 rounded-surface border border-line bg-paper-raised/70 p-4 sm:p-5">
      <figcaption className="type-small font-medium text-ink">{title}</figcaption>
      <ul className="mt-4 grid gap-4">
        {models.map((m) => {
          const strong = m.id === highlight
          return (
            <li key={m.id} className="grid gap-1.5 sm:grid-cols-[minmax(0,13rem)_minmax(0,1fr)_7.5rem] sm:items-center sm:gap-4">
              <div>
                <p className={cn('type-small text-ink', strong && 'font-semibold')}>{m.name}</p>
                <p className="type-caption text-ink-muted">{m.change}</p>
              </div>
              <div className="h-3 rounded-full bg-mist" title={`${m.name}: ${pct(m.accuracy.value)} (95% interval ${pct(m.accuracy.low)}–${pct(m.accuracy.high)})`}>
                <div aria-hidden="true" className={cn('h-full rounded-full', strong ? 'bg-chart-1' : 'bg-chart-1/45')} style={{ width: pct(m.accuracy.value) }} />
              </div>
              <p className="type-small tabular sm:text-right">
                <span className={cn('text-ink', strong ? 'font-semibold' : 'font-medium')}>{pct(m.accuracy.value)}</span>{' '}
                <span className="type-caption text-ink-muted">
                  {(m.accuracy.low * 100).toFixed(1)}–{(m.accuracy.high * 100).toFixed(1)}
                </span>
              </p>
            </li>
          )
        })}
      </ul>
      {note ? <p className="type-caption mt-4 text-ink-soft">{note}</p> : null}
      <SourceNote paths={sources} className={note ? 'mt-1.5' : 'mt-5'} />
    </figure>
  )
}
