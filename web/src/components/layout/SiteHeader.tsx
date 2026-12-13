import { useEffect, useId, useRef, useState } from 'react'
import { Link, NavLink, useLocation } from 'react-router'
import { ArrowUpRightIcon, ListIcon, XIcon } from '@phosphor-icons/react'
import { cn } from '@/lib/cn'
import { PRIMARY_NAV, REPOSITORY_URL, SITE_NAME } from '@/lib/site'

/** Pill link inside the bar: soft wash on hover, paper pill for the current page. */
const pillLink =
  'glass-pill type-nav inline-flex h-10 items-center gap-1.5 rounded-full px-3.5 text-ink-soft ' +
  'hover:text-ink aria-[current=page]:text-ink'

const menuLink =
  'glass-pill type-nav flex min-h-12 items-center justify-between rounded-2xl px-4 text-base text-ink-soft ' +
  'hover:text-ink aria-[current=page]:text-ink'

/**
 * Floating, translucent header. The outer element is a transparent sticky
 * strip that reserves --header-height; only the rounded bar (and the open
 * mobile menu) take pointer events, so content beside the bar stays usable.
 */
export function SiteHeader() {
  const [menuOpen, setMenuOpen] = useState(false)
  const menuId = useId()
  const headerRef = useRef<HTMLElement>(null)
  const { pathname } = useLocation()

  // Close the mobile menu whenever the page changes.
  const [lastPath, setLastPath] = useState(pathname)
  if (lastPath !== pathname) {
    setLastPath(pathname)
    setMenuOpen(false)
  }

  // Close on Escape or on a press outside the header.
  useEffect(() => {
    if (!menuOpen) return
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'Escape') setMenuOpen(false)
    }
    const onPointerDown = (event: PointerEvent) => {
      if (!headerRef.current?.contains(event.target as Node)) setMenuOpen(false)
    }
    document.addEventListener('keydown', onKeyDown)
    document.addEventListener('pointerdown', onPointerDown)
    return () => {
      document.removeEventListener('keydown', onKeyDown)
      document.removeEventListener('pointerdown', onPointerDown)
    }
  }, [menuOpen])

  return (
    <header ref={headerRef} className="pointer-events-none sticky top-0 z-40 px-3 py-3 sm:px-5">
      <div className="nav-surface pointer-events-auto mx-auto flex h-14 max-w-[1400px] items-center justify-between gap-4 rounded-full pr-2 pl-5 sm:pl-6">
        <Link
          to="/"
          className="type-label inline-flex h-10 items-center whitespace-nowrap transition-opacity duration-200 hover:opacity-70"
        >
          {SITE_NAME}
        </Link>

        <nav aria-label="Primary" className="hidden md:block">
          <ul className="flex items-center gap-0.5">
            {PRIMARY_NAV.map((item) => (
              <li key={item.to}>
                <NavLink to={item.to} end={item.end} className={pillLink}>
                  {item.label}
                </NavLink>
              </li>
            ))}
            <li>
              <a href={REPOSITORY_URL} target="_blank" rel="noopener noreferrer" className={pillLink}>
                GitHub
                <ArrowUpRightIcon aria-hidden="true" className="size-3.5 opacity-60" />
                <span className="sr-only"> (opens in a new tab)</span>
              </a>
            </li>
          </ul>
        </nav>

        <button
          type="button"
          className="glass-pill inline-flex size-10 items-center justify-center rounded-full text-ink md:hidden"
          aria-expanded={menuOpen}
          aria-controls={menuId}
          onClick={() => setMenuOpen((open) => !open)}
        >
          {menuOpen ? (
            <XIcon aria-hidden="true" className="size-5" />
          ) : (
            <ListIcon aria-hidden="true" className="size-5" />
          )}
          <span className="sr-only">{menuOpen ? 'Close menu' : 'Open menu'}</span>
        </button>
      </div>

      <nav
        id={menuId}
        aria-label="Primary"
        hidden={!menuOpen}
        // Overlays the page below the bar instead of pushing it down.
        className={cn(
          'nav-surface nav-surface-dense pointer-events-auto absolute inset-x-3 top-[calc(100%-0.25rem)] rounded-3xl p-2 sm:inset-x-5 md:hidden',
        )}
      >
        <ul className="flex flex-col gap-0.5">
          {PRIMARY_NAV.map((item) => (
            <li key={item.to}>
              <NavLink to={item.to} end={item.end} className={menuLink}>
                {item.label}
              </NavLink>
            </li>
          ))}
          <li>
            <a href={REPOSITORY_URL} target="_blank" rel="noopener noreferrer" className={menuLink}>
              GitHub
              <ArrowUpRightIcon aria-hidden="true" className="size-4 opacity-60" />
              <span className="sr-only"> (opens in a new tab)</span>
            </a>
          </li>
        </ul>
      </nav>
    </header>
  )
}
