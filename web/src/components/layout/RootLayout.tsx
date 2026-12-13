import { Outlet } from 'react-router'
import { useNavigationScroll } from '@/hooks/useNavigationScroll'
import { SiteFooter } from './SiteFooter'
import { SiteHeader } from './SiteHeader'
import { SkipLink } from './SkipLink'

const MAIN_ID = 'main'

/** Shared shell for every route. */
export function RootLayout() {
  useNavigationScroll(MAIN_ID)

  return (
    <div className="flex min-h-dvh flex-col">
      <SkipLink targetId={MAIN_ID} />
      <SiteHeader />
      <main id={MAIN_ID} tabIndex={-1} className="flex-1">
        <Outlet />
      </main>
      <SiteFooter />
    </div>
  )
}
