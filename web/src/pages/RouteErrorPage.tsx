import { isRouteErrorResponse, useRouteError } from 'react-router'
import { pageTitle } from '@/lib/site'
import { PageIntro } from '@/components/content/PageIntro'
import { Button } from '@/components/ui/Button'
import { NotFoundPage } from './NotFoundPage'

/** Rendered inside the site layout when a route throws while rendering. */
export function RouteErrorPage() {
  const error = useRouteError()
  if (isRouteErrorResponse(error) && error.status === 404) return <NotFoundPage />

  if (import.meta.env.DEV) console.error(error)

  return (
    <>
      <title>{pageTitle('Something went wrong')}</title>
      <PageIntro title="Something went wrong" lede="Reload the page to try again.">
        <Button to="/" variant="secondary">
          Go to the home page
        </Button>
      </PageIntro>
    </>
  )
}
