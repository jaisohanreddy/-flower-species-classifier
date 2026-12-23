/**
 * Deployment mode, fixed at build time.
 *
 * Set VITE_STATIC_DEPLOYMENT=true only for the public static build (for
 * example on Cloudflare Pages). In that build there is no inference API: the
 * site makes no requests to /api/models or /api/predict, and the upload panel
 * previews images locally and explains that live classification needs the
 * project running on your own computer.
 *
 * Unset (the default, and what `npm run dev` uses), the site talks to the
 * local inference API exactly as before.
 */
export const STATIC_DEPLOYMENT =
  (import.meta.env.VITE_STATIC_DEPLOYMENT as string | undefined) === 'true'

/** Where the local set-up (API plus website) is documented. */
export const LOCAL_SETUP_PATH = 'web/README.md#commands'
