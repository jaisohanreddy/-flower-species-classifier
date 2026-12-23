import { Link } from 'react-router'
import { cosmosField } from '@/assets/backgrounds/cosmos-field'
import { PRIMARY_NAV, REPOSITORY_URL, SITE_NAME } from '@/lib/site'
import { ImageCredits } from '@/components/media/ImageCredits'
import { MediaCredit } from '@/components/media/MediaCredit'
import { Container } from '@/components/ui/Container'

/** Site footer: navigation, repository, licensing statement and media credits. */
export function SiteFooter() {
  return (
    // Opaque and positioned, so fixed backgrounds never show through.
    <footer className="relative mt-24 border-t border-line bg-paper">
      <Container width="wide" className="grid gap-10 py-12 md:grid-cols-[1.4fr_1fr] md:py-16">
        <div className="max-w-md">
          <p className="type-label">{SITE_NAME}</p>
          <p className="mt-3 text-sm leading-relaxed text-ink-muted">
            Code: MIT License. Images: own licences, listed below. Model weights and dataset images are
            not included.{' '}
            <a
              href="/THIRD_PARTY_NOTICES.txt"
              className="underline decoration-line-strong underline-offset-4 transition-colors duration-300 hover:text-ink"
            >
              Third-party notices
            </a>
          </p>
          <MediaCredit credit={cosmosField.credit} className="mt-4" />
          <ImageCredits className="mt-2" />
        </div>

        <nav aria-label="Footer" className="md:justify-self-end">
          <ul className="grid grid-cols-2 gap-x-10 gap-y-1 text-sm">
            {PRIMARY_NAV.map((item) => (
              <li key={item.to}>
                <Link
                  to={item.to}
                  className="inline-flex min-h-11 items-center text-ink-soft transition-colors duration-300 hover:text-ink"
                >
                  {item.label}
                </Link>
              </li>
            ))}
            <li>
              <a
                href={REPOSITORY_URL}
                target="_blank"
                rel="noopener noreferrer"
                className="inline-flex min-h-11 items-center text-ink-soft transition-colors duration-300 hover:text-ink"
              >
                GitHub
                <span className="sr-only"> (opens in a new tab)</span>
              </a>
            </li>
          </ul>
        </nav>
      </Container>
    </footer>
  )
}
