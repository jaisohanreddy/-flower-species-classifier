import type { ReactNode } from 'react'
import { cn } from '@/lib/cn'
import { SourceNote } from '@/components/content/SourceNote'

interface DataTableProps {
  caption: string
  columns: readonly string[]
  rows: readonly (readonly ReactNode[])[]
  /** Repository files the values come from. */
  sources?: readonly string[]
  note?: ReactNode
  /** Index of a row to emphasise (for example the selected method). */
  highlightRow?: number
  className?: string
}

/** Compact, accessible results table that scrolls sideways on small screens. */
export function DataTable({ caption, columns, rows, sources, note, highlightRow, className }: DataTableProps) {
  return (
    <figure className={cn('min-w-0', className)}>
      <div className="overflow-x-auto rounded-surface border border-line bg-paper-raised/70">
        <table className="w-full border-collapse text-left text-sm">
          <caption className="type-small px-4 pt-3 pb-2 text-left font-medium text-ink">{caption}</caption>
          <thead>
            <tr className="border-y border-line bg-mist/60">
              {columns.map((c) => (
                <th key={c} scope="col" className="px-4 py-2.5 font-medium whitespace-nowrap text-ink-soft">
                  {c}
                </th>
              ))}
            </tr>
          </thead>
          <tbody className="tabular">
            {rows.map((row, i) => (
              <tr key={i} className={cn('border-b border-line last:border-b-0', i === highlightRow && 'bg-accent-soft/50 font-medium text-ink')}>
                {row.map((cell, j) =>
                  j === 0 ? (
                    <th key={j} scope="row" className="px-4 py-2.5 font-medium text-ink">
                      {cell}
                    </th>
                  ) : (
                    <td key={j} className="min-w-[6.5rem] px-4 py-2.5 text-ink-soft">
                      {cell}
                    </td>
                  ),
                )}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {note ? <p className="type-caption mt-2 text-ink-soft">{note}</p> : null}
      {sources?.length ? <SourceNote paths={sources} className="mt-1.5" /> : null}
    </figure>
  )
}
