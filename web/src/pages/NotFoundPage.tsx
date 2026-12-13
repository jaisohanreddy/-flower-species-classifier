import { pageTitle } from '@/lib/site'
import { PageIntro } from '@/components/content/PageIntro'
import { Button } from '@/components/ui/Button'

export function NotFoundPage() {
  return (
    <>
      <title>{pageTitle('Page not found')}</title>
      <PageIntro title="Page not found">
        <Button to="/" variant="secondary">
          Go to the home page
        </Button>
      </PageIntro>
    </>
  )
}
