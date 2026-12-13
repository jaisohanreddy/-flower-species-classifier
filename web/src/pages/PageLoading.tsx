/**
 * Shown while a page's code chunk loads on a first visit straight to that
 * address. Keeps roughly the page intro's height so the footer does not jump.
 */
export function PageLoading() {
  return (
    <div role="status" aria-live="polite" className="mx-auto min-h-[60dvh] w-full max-w-6xl px-4 pt-12 sm:px-6 md:pt-20 lg:px-10">
      <span className="sr-only">Loading page</span>
      <div aria-hidden="true" className="h-12 w-56 max-w-full rounded-full bg-mist motion-safe:animate-pulse" />
      <div aria-hidden="true" className="mt-6 h-4 w-full max-w-xl rounded-full bg-mist motion-safe:animate-pulse" />
      <div aria-hidden="true" className="mt-3 h-4 w-4/5 max-w-lg rounded-full bg-mist motion-safe:animate-pulse" />
    </div>
  )
}
