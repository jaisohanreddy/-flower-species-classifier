/** Site-wide constants: name, links and primary navigation. */

export const SITE_NAME = 'Flower Species Classifier'

export const REPOSITORY_URL = 'https://github.com/jaisohanreddy/-flower-species-classifier'

export interface NavItem {
  label: string
  to: string
  /** Match only the exact path (used for the home link). */
  end?: boolean
}

export const PRIMARY_NAV: readonly NavItem[] = [
  { label: 'Home', to: '/', end: true },
  { label: 'Research', to: '/research' },
  { label: 'Models', to: '/models' },
  { label: 'Demo', to: '/demo' },
]

/** Format a page title for the document <title>. */
export function pageTitle(title?: string): string {
  return title ? `${title} | ${SITE_NAME}` : SITE_NAME
}

/**
 * GitHub link for a repository path. Paths ending in "/" are directories;
 * a "#L10-L20" suffix links to a line range.
 */
export function repositoryHref(path: string): string {
  return `${REPOSITORY_URL}/${path.endsWith('/') ? 'tree' : 'blob'}/main/${path.replace(/\/$/, '')}`
}
