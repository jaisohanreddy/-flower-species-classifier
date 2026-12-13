import { useMediaQuery } from './useMediaQuery'

/** True when the visitor has asked the operating system to reduce motion. */
export function usePrefersReducedMotion(): boolean {
  return useMediaQuery('(prefers-reduced-motion: reduce)')
}
