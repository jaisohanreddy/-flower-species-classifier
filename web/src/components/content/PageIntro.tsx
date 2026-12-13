import type { ReactNode } from 'react'
import { cn } from '@/lib/cn'
import { Container } from '@/components/ui/Container'
import { Heading } from '@/components/ui/Heading'
import { Text } from '@/components/ui/Text'

interface PageIntroProps {
  title: ReactNode
  /** One or two sentences that set up the page (aim for 25 words or fewer). */
  lede?: ReactNode
  /** Optional small label above the title. Use sparingly across the site. */
  eyebrow?: string
  children?: ReactNode
  className?: string
}

/** Opening block for an inner page: the page's single <h1> and its lede. */
export function PageIntro({ title, lede, eyebrow, children, className }: PageIntroProps) {
  return (
    <header className={cn('pt-12 pb-12 md:pt-20 md:pb-16', className)}>
      <Container>
        <div className="max-w-3xl">
          {eyebrow ? (
            <Text variant="label" className="mb-5 text-ink-muted">
              {eyebrow}
            </Text>
          ) : null}
          <Heading as="h1" size="lg">
            {title}
          </Heading>
          {lede ? (
            <Text variant="lede" className="mt-6 max-w-[60ch]">
              {lede}
            </Text>
          ) : null}
          {children ? <div className="mt-8">{children}</div> : null}
        </div>
      </Container>
    </header>
  )
}
