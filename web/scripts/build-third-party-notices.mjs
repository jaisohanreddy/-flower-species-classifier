#!/usr/bin/env node
/**
 * Writes public/THIRD_PARTY_NOTICES.txt from the licence files of the
 * installed packages that end up in the production website: the three
 * self-hosted fonts and the runtime JavaScript libraries. Zero dependencies.
 *
 *   node scripts/build-third-party-notices.mjs           # write the file
 *   node scripts/build-third-party-notices.mjs --check   # fail if it is stale
 *
 * Every licence text is copied verbatim from node_modules; nothing is typed in
 * by hand. The script stops if a package, its licence file or its declared
 * licence is missing or different from what is expected. Not part of the
 * build: re-run it after upgrading any package listed below.
 */
import { readFileSync, writeFileSync } from 'node:fs'
import { join, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'

const WEB = resolve(fileURLToPath(new URL('..', import.meta.url)))
const OUT = join(WEB, 'public', 'THIRD_PARTY_NOTICES.txt')

/**
 * Vite's LICENSE.md starts with Vite's own MIT licence, then appends the
 * licences of dependencies bundled inside the published Vite package (its
 * dev-server and build tooling, which do not reach the website). Only the
 * core section applies to the small runtime helper Vite emits into the
 * build, so the text is cut, verbatim, just before this heading.
 */
const VITE_CORE_END = '# Licenses of bundled dependencies'

/** [package, display name, licence file, expected SPDX id, optional end marker] */
const PACKAGES = [
  ['@fontsource-variable/bodoni-moda', 'Bodoni Moda (font)', 'LICENSE', 'OFL-1.1'],
  ['@fontsource-variable/geist', 'Geist (font)', 'LICENSE', 'OFL-1.1'],
  ['@fontsource-variable/geist-mono', 'Geist Mono (font)', 'LICENSE', 'OFL-1.1'],
  ['react', 'React', 'LICENSE', 'MIT'],
  ['react-dom', 'React DOM', 'LICENSE', 'MIT'],
  ['react-router', 'React Router', 'LICENSE.md', 'MIT'],
  ['scheduler', 'Scheduler', 'LICENSE', 'MIT'],
  ['cookie-es', 'cookie-es', 'LICENSE', 'MIT'],
  ['@remix-run/route-pattern', '@remix-run/route-pattern', 'LICENSE', 'MIT'],
  ['@phosphor-icons/react', 'Phosphor Icons (React)', 'LICENSE', 'MIT'],
  // Build tools whose own code is emitted into the production build: Tailwind
  // CSS generates the stylesheet (and keeps its licence banner in it); Vite
  // injects its module-preload helper into the JavaScript bundle.
  ['tailwindcss', 'Tailwind CSS', 'LICENSE', 'MIT'],
  ['vite', 'Vite (core licence; bundled-dependency licences omitted, see note)', 'LICENSE.md', 'MIT', VITE_CORE_END],
]

const RULE = '='.repeat(78)

function repoUrl(repository) {
  const raw = typeof repository === 'string' ? repository : repository?.url
  if (!raw) return null
  const url = raw.replace(/^git\+/, '').replace(/\.git$/, '')
  return /^[\w.-]+\/[\w.-]+$/.test(url) ? `https://github.com/${url}` : url
}

function section([name, label, licenceFile, expected, endMarker]) {
  const dir = join(WEB, 'node_modules', ...name.split('/'))
  const pkg = JSON.parse(readFileSync(join(dir, 'package.json'), 'utf8'))
  if (pkg.license !== expected) {
    throw new Error(`${name}: package.json declares "${pkg.license}", expected "${expected}"`)
  }
  let text = readFileSync(join(dir, licenceFile), 'utf8').replace(/\r\n/g, '\n')
  if (endMarker) {
    const end = text.indexOf(`\n${endMarker}`)
    if (end === -1) throw new Error(`${name}: "${endMarker}" not found in ${licenceFile}`)
    text = text.slice(0, end)
  }
  if (expected === 'MIT' && !text.includes('MIT License')) {
    throw new Error(`${name}: ${licenceFile} does not contain the MIT License text`)
  }
  text = text.trimEnd()
  const lines = [
    RULE,
    `${label}`,
    `Package:  ${name}@${pkg.version}`,
    `Licence:  ${pkg.license}`,
  ]
  const repo = repoUrl(pkg.repository)
  if (repo) lines.push(`Source:   ${repo}`)
  lines.push(RULE, '', text, '')
  return lines.join('\n')
}

const header = `THIRD-PARTY NOTICES
Flower Species Classifier website

The website's own code is released under the MIT License (see LICENSE in the
repository). The production build also includes the third-party fonts and
JavaScript libraries listed below. Each is distributed under its own licence,
reproduced here in full, as copied from the installed package.

Images shown on the site are not covered here; their authors, sources,
licences and changes are listed under "Image credits and licences" in the
site footer.

Contents:
${PACKAGES.map(([name, label]) => `  - ${label} (${name})`).join('\n')}

Note on Vite: its LICENSE.md also lists the licences of third-party code
bundled inside the published Vite package (its dev server and build tooling).
That code is not part of this website, so only Vite's own licence is
reproduced below.
`

const output = [header, ...PACKAGES.map(section)].join('\n')

if (process.argv.includes('--check')) {
  let current = ''
  try {
    current = readFileSync(OUT, 'utf8')
  } catch {
    // Missing file: reported as stale below.
  }
  if (current !== output) {
    console.error(`${OUT} is missing or out of date; run: node scripts/build-third-party-notices.mjs`)
    process.exit(1)
  }
  console.log('THIRD_PARTY_NOTICES.txt is up to date.')
} else {
  writeFileSync(OUT, output)
  console.log(`Wrote ${OUT} (${PACKAGES.length} packages).`)
}
