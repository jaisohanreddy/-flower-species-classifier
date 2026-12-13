import type { ReactNode } from 'react'
import { InfoIcon, WarningCircleIcon, type Icon } from '@phosphor-icons/react'
import { cn } from '@/lib/cn'

type NoticeTone = 'info' | 'caution'

const tones: Record<NoticeTone, { frame: string; icon: string; Icon: Icon }> = {
  info: { frame: 'bg-accent-soft/60 border-accent/20', icon: 'text-accent', Icon: InfoIcon },
  caution: { frame: 'bg-caution-soft border-caution/25', icon: 'text-caution', Icon: WarningCircleIcon },
}

interface NoticeProps {
  tone?: NoticeTone
  title: ReactNode
  children?: ReactNode
  className?: string
}

/**
 * A short, framed statement the reader must not miss, for example the
 * boundary between published evaluation results and visitor predictions.
 */
export function Notice({ tone = 'info', title, children, className }: NoticeProps) {
  const { frame, icon, Icon } = tones[tone]
  return (
    <aside
      className={cn('flex gap-4 rounded-surface border p-5 md:p-6', frame, className)}
    >
      <Icon aria-hidden="true" weight="regular" className={cn('mt-0.5 size-5 shrink-0', icon)} />
      <div className="min-w-0">
        <p className="font-medium text-ink">{title}</p>
        {children ? <div className="mt-1.5 text-sm leading-relaxed text-ink-soft">{children}</div> : null}
      </div>
    </aside>
  )
}
