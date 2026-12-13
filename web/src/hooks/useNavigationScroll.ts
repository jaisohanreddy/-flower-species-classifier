import { useEffect, useRef } from 'react'
import { useLocation, useNavigationType } from 'react-router'

/**
 * Scroll and focus handling for client-side navigation.
 *
 * - New page (push/replace, no hash): jump to the top instantly and move
 *   focus to the main region, so screen-reader users hear the new page.
 * - Link to a section (#hash): scroll smoothly to it (instantly when reduced
 *   motion is preferred) and move focus to the section.
 * - Back/forward: left to the browser's own scroll restoration.
 * - First load: no focus change; a hash in the URL is honoured instantly.
 */
export function useNavigationScroll(mainId: string): void {
  const { pathname, hash, key } = useLocation()
  const navigationType = useNavigationType()
  const isFirstRender = useRef(true)

  useEffect(() => {
    const firstRender = isFirstRender.current
    isFirstRender.current = false

    if (!firstRender && navigationType === 'POP') return

    if (hash) {
      const target = document.getElementById(decodeURIComponent(hash.slice(1)))
      if (!target) return
      // Read at navigation time so a settings change never triggers a scroll.
      const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches
      target.scrollIntoView({
        behavior: firstRender || reducedMotion ? 'instant' : 'smooth',
        block: 'start',
      })
      if (!firstRender) focusWithoutScroll(target)
      return
    }

    if (firstRender) return
    window.scrollTo({ top: 0, left: 0, behavior: 'instant' })
    const main = document.getElementById(mainId)
    if (main) focusWithoutScroll(main)
    // `key` changes on every navigation, including repeat clicks on one link.
  }, [pathname, hash, key, navigationType, mainId])
}

function focusWithoutScroll(element: HTMLElement): void {
  if (!element.hasAttribute('tabindex')) element.setAttribute('tabindex', '-1')
  element.focus({ preventScroll: true })
}
