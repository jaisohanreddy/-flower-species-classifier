/** First focusable element on every page: jumps keyboard users past the header. */
export function SkipLink({ targetId }: { targetId: string }) {
  return (
    <a
      href={`#${targetId}`}
      // not-sr-only resets padding, so the padding is applied with the focus variants.
      className="sr-only rounded-full bg-accent text-sm font-medium text-on-accent focus:not-sr-only focus:fixed focus:top-3 focus:left-3 focus:z-50 focus:px-5 focus:py-3"
    >
      Skip to content
    </a>
  )
}
