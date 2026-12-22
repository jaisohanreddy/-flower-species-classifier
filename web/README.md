# Flower Species Classifier website

The portfolio website for the research project in the parent folder. Built with React 19, Vite 8, TypeScript 7, Tailwind CSS 4 and React Router 8.

The site talks to the local inference API in [`../api`](../api) over HTTP for live predictions. It never reads model weights, checkpoints or research results from the parent folder directly: every figure on the Research and Models pages is a value copied into `src/content/research.ts`, and every live prediction arrives as JSON from the API.

## Commands

Requires Node.js 22.22 or newer.

```bash
npm install
npm run dev        # development server at http://localhost:5173
npm run build      # type check, then production build into dist/
npm run preview    # serve dist/ locally
npm run typecheck  # TypeScript only
npm run lint       # oxlint, warnings fail
```

For live predictions, start the inference API from the repository root in a
second terminal:

```bash
python -m api.run --port 8000
```

`vite.config.ts` proxies `/api` to `http://127.0.0.1:8000`, so the browser
reaches it same-origin. The API binds localhost only and sends no CORS headers.
Without it running, the upload panel still previews images and the demo reports
that the classifier did not respond.

`npm run lint` passes file paths to oxlint explicitly, because oxlint skips git-ignored folders even with `--no-ignore` and the repository's root `.gitignore` is an allow-list that excludes anything it does not name.

## Browser smoke test

```bash
npm run smoke
```

`scripts/ui-smoke.mjs` drives real Chrome over the DevTools Protocol and checks
the live demo end to end: upload and prediction, switching between the three
models, cancellation when the image or model changes mid-request,
stale-result protection, error presentation, keyboard access to the selector,
responsive layout, reduced motion, and that the botanical hero still renders
with the selector in place. It adds **no dependencies** — it uses Node's
built-in `WebSocket` and `fetch`.

**Prerequisites**

| Need | Why |
|---|---|
| `npm install` in `web/` | the script starts the Vite dev server itself |
| Google Chrome or Chromium | the browser under test; set `CHROME_PATH` if it is installed somewhere unusual |
| The trained checkpoints in the repository root | the script starts `python -m api.run`, which refuses to serve without them |
| Python with the project requirements | set `PYTHON` to override; it defaults to `../.venv/bin/python`, then `python3` |

No dataset is required. The upload fixtures are this site's own licensed
meadow photographs from `src/assets/meadow-flowers`, never Kaggle or Oxford
images, so the test runs from a clean checkout.

**What it starts and cleans up.** It reuses an inference API already listening
on port 8000 and otherwise starts one; it always starts Vite on port 5174 and
Chrome on debugging port 9333. Every process it starts is terminated on exit,
including on failure or Ctrl-C. Override the ports with `SMOKE_API_PORT`,
`SMOKE_WEB_PORT` and `SMOKE_CDP_PORT` — but note that `vite.config.ts` proxies
`/api` to port 8000, so changing `SMOKE_API_PORT` alone will not work.

**Exit codes:** `0` all assertions passed, `1` an assertion or the harness
failed, `2` the environment is misconfigured (bad port, missing `CHROME_PATH`).

Screenshots go to a temporary directory, never into the repository; the path is
printed at the end of every run and is worth opening when something fails.

## Structure

```text
src/
├── main.tsx                 entry point
├── app/router.tsx           route table (Home, Research, Models, Demo, 404)
├── content/research.ts      every research figure and code excerpt, each tied to its source file
├── pages/                   one component per route (Research, Models and Demo load as separate chunks)
├── components/
│   ├── layout/              RootLayout, SiteHeader, SiteFooter, SkipLink
│   ├── ui/                  Button, Container, Section, Heading, Text
│   ├── content/             PageIntro, Prose, Notice, SourceNote
│   ├── media/               BotanicalBackground, MeadowFlora (+ meadow-layout, meadow-motion),
│   │                        MediaCredit, ImageCredits, botanical-types
│   ├── research/            Chapter, DataTable, CodeExcerpt, ResultBars, Diagrams
│   ├── sections/            HomeHero
│   └── upload/              ImageDropzone
├── hooks/                   useMediaQuery, usePrefersReducedMotion, useNavigationScroll
├── lib/                     cn, site (name, links, navigation), image-file (upload checks),
│                            image-credits (every image and its licence)
├── styles/index.css         design tokens, fonts, base styles, background layers
└── assets/                  media imported by components (see assets/README.md)
    ├── backgrounds/         one folder per scene: image variants + index.ts (scene definition)
    └── meadow-flowers/      transparent flower heads + index.ts (anchors, tones, credits)
```

## Botanical background

`BotanicalBackground` paints full-bleed meadow photography (or footage, when a scene has it) behind a section:

```tsx
<section className="relative isolate">
  <BotanicalBackground scene={cosmosField} overlay="soft" haze drift priority />
  {/* content */}
</section>
<section className="relative bg-paper">{/* slides over the meadow */}</section>
```

| Prop | Default | Purpose |
|---|---|---|
| `scene` | (required) | A `BotanicalScene` from `src/assets/backgrounds/*`: image variants, optional mobile image and video, credit |
| `attachment` | `fixed` | `fixed` fills the viewport behind its section; `contained` fills the nearest positioned ancestor |
| `overlay` | `soft` | Readability wash in the page colour: `none`, `soft` (text on the left), `center` (centred text; elliptical, so the meadow stays visible around it) or `strong` (all over) |
| `haze` | `true` | Atmospheric haze across the top |
| `drift` | `false` | Slow CSS push-in on the still image |
| `priority` | `false` | Fetch the image with high priority (use for the above-the-fold background only) |

**Behaviour:**
- **Image selection:** phones (below 48rem) and portrait screens up to 75rem (portrait tablets) get the portrait crop; other screens get the 3:2 image. The condition is `PORTRAIT_QUERY` in `BotanicalBackground.tsx`, mirrored in `index.css`. The browser picks AVIF, WebP or JPEG and the size from `srcset`, so only one file is downloaded.
- **Loading:** a 32 px blurred preview (inline data URI) shows instantly; the full image fades in when it loads.
- **Video (when a scene has it):** only on landscape and wide screens. It is never shown with reduced motion, Save-Data or 2G, and mounts only after the page `load` event and an idle callback, so it never competes with the interface.
- **Pausing:** video pauses, and drift stops, when the section is off screen or the tab is hidden. The fixed layer is also hidden when off screen.
- **Motion:** no JavaScript animation loops. Motion is a CSS transform keyframe or native video playback. `prefers-reduced-motion` removes both.
- **Dark mode:** the media is dimmed and the washes use the dark page colour.
- **Stacking:** the background's section must create a stacking context (`relative isolate`). Content after it needs an opaque, positioned background (`relative bg-paper`) to slide over it.

**Adding seamless looping footage:**
1. **Clip:** 8 to 12 seconds, locked-off camera, no cuts, no people.
2. **Seamless loop:** cross-fade the clip's tail into its head. With clip length `L` and fade `F` (for example 1.5 s), this ffmpeg filter blends the last `F` seconds into the first `F`, so the last frame flows into the first:

   ```bash
   ffmpeg -i in.mp4 -filter_complex \
     "[0:v]trim=start=F,setpts=PTS-STARTPTS[body];[0:v]trim=duration=F,setpts=PTS-STARTPTS[head];\
      [body][head]xfade=transition=fade:duration=F:offset=L-2*F,scale=1920:-2,fps=24[v]" \
     -map "[v]" -an loop.mp4
   ```

   Replace `L` and `F` with numbers.
3. **Encode without audio:**

   ```bash
   ffmpeg -i loop.mp4 -c:v libvpx-vp9 -crf 36 -b:v 0 -row-mt 1 -an meadow.webm
   ffmpeg -i loop.mp4 -c:v libx264 -crf 26 -preset slow -pix_fmt yuv420p -movflags +faststart -an meadow.mp4
   ```

   Aim for 4 MB or less per file.
4. **Wire it up:** import both files in the scene's `index.ts` and set `video: { sources: [{ src: webm, type: 'video/webm' }, { src: mp4, type: 'video/mp4' }] }`. Keep the still image as the first frame shown and as the phone image.
5. **Record provenance:** add the source and licence to `src/assets/README.md`.

## Research content

All figures, tables, charts and code excerpts on the site come from `src/content/research.ts`. Each value is copied from a frozen file in the parent repository and carries that file's path, which the page shows as a source link. The website never computes, averages or re-rounds research results.

- **Code excerpts** are verbatim line ranges from the repository (file, lines and a GitHub link are shown). If the research code changes, re-check that each excerpt still matches its line range.
- **Results chart** (`ResultBars`) draws test accuracy as bars on a 0–100% scale, with the value and its published 95% interval printed beside each bar and a tooltip on each bar. It uses `--chart-1`, checked for contrast in light and dark mode.
- **Repository links** are built with `repositoryHref()` in `src/lib/site.ts`: paths ending in `/` link to a directory, and `#L10-L20` links to a line range. Link only files committed to the repository.
- **Page structure:** Research has five sections (architecture, implementation, experiments and results, open-set recognition, testing and code). Models is a one-minute summary of the final model and links to Research for method and results. Demo documents the three configurations the live demo can run, which model is the default, and how each one rejects.
- **Stage 4 thresholds** are shown per seed and never averaged, matching the protocol.

## Interactive meadow

`MeadowFlora` adds photographic foreground flowers over the meadow photograph on the home hero. Visitors can brush through them with the cursor.

**Layers:** photograph (z −10), then readability wash, then flowers (z −5), then content. The flower layer has `pointer-events: none` and `aria-hidden`, so it can never intercept clicks, focus or screen readers.

**Placement** (`meadow-layout.ts`) is seeded and depends only on the hero's size and the box around the heading, supporting text and upload panel:
- **Counts:** about 24 flowers on desktop (1024px and up), 12 on tablet and 7 on phones. Fewer are placed if they cannot fit well.
- **Depth tiers:** far, mid and near, from height in the scene. Far flowers are smaller, softly blurred and hazier.
- **Natural spacing:** the same head is never placed next to another copy of itself. Each flower varies in mirroring, tilt, size and brightness. Love-in-a-mist is capped (2 on desktop, 1 elsewhere) so blue stays sparing.
- **Clearance:** each head's full image footprint keeps 28px or more away from the protected content. Each flower also gets a bend limit computed from that gap, so a swaying head can never reach the content.

**Motion** (`meadow-motion.ts`) runs one `requestAnimationFrame` loop, outside React, that writes `rotate()` transforms:
- **Stem:** each flower rotates about its stem base; each head also turns about the stem tip.
- **Target angle:** each flower's target combines:
  - ambient sway (two slow oscillators per flower, individual speeds and phases),
  - a breeze wave that rolls across the meadow every 11 seconds,
  - a bend away from the cursor: up to 13° beside it, falling off smoothly with distance (Gaussian).
- **Brushing:** fast cursor movement adds a small, capped impulse.
- **Recovery:** each flower follows its target through a slightly under-damped spring, so it eases back with a soft settle and never jumps.
- **Pointer types:** the cursor response is enabled only for fine pointers with hover (mouse, trackpad). Touch devices get the ambient sway and breeze only, updated at about 30fps.
- **Pausing:** the loop stops when the hero is off screen or the tab is hidden. With `prefers-reduced-motion`, no loop runs and the flowers stay still.

**Cost** (headless Chrome, 1440×900, 24 flowers):
- **Main thread:** about 41ms/s above a static page with the cursor still (about 4% of one core); the script itself is about 0.1ms per frame.
- **Frames:** 60fps with no frames over 25ms.
- **Download:** about 210KB of flower images, loaded at low priority after the hero photograph.

The photograph's own slow zoom is now very small (scale 1.01 to 1.03 over 70 seconds), so the flowers carry the movement.

## Design tokens

All tokens are in `src/styles/index.css`. Colours are CSS variables, light by default and dark when the operating system prefers it, exposed as Tailwind colours:

| Token | Use |
|---|---|
| `paper`, `paper-raised`, `mist` | Backgrounds: warm white, raised surface, lavender-grey surface |
| `ink`, `ink-soft`, `ink-muted` | Headings, body text, secondary text |
| `accent`, `accent-strong`, `accent-soft`, `on-accent` | Muted lavender: the only interactive colour |
| `rose`, `rose-soft`, `sky`, `sky-soft` | Dusty pink and powder blue: decoration only, never text or controls |
| `caution`, `caution-soft` | Notices that need attention |
| `line`, `line-strong` | Hairlines and borders |

All text pairs meet WCAG AA contrast in both modes.

**Shape:** controls are full pills; surfaces use `rounded-surface` (1rem).

## Typography

All fonts are under the SIL Open Font License 1.1 and are self-hosted through Fontsource. No third-party font requests are made.

| Role | Family | Notes |
|---|---|---|
| Headings | Bodoni Moda (variable: weight 400 to 900, optical size 6 to 96, italic) | High-contrast Didone. `font-optical-sizing: auto` matches the hairlines to each size. Regular weight; medium for the smallest display size |
| Body, navigation, labels | Geist (variable) | Neutral, highly readable sans |
| Figures, file names | Geist Mono (variable) | |

Use the `type-*` utilities (or the `Heading` and `Text` components that apply them) instead of raw font classes:

| Utility | Component | Use |
|---|---|---|
| `type-display-xl` | `<Heading size="xl">` | Home hero headline (40 to 72 px, fluid) |
| `type-display-lg` | `<Heading size="lg">` | Inner page titles (34 to 56 px) |
| `type-display-md` | `<Heading size="md">` | Section headings (26 to 36 px) |
| `type-display-sm` | `<Heading size="sm">` | Sub-sections and prose headings (22 to 26 px, medium weight) |
| `type-lede` | `<Text variant="lede">` | Opening paragraph (17 to 19 px) |
| `type-body` | `<Text>` | Body copy (16 px, line height 1.7) |
| `type-small` | `<Text variant="small">` | Secondary copy (14 px) |
| `type-caption` | `<Text variant="caption">` | Captions and credits (12 px, muted) |
| `type-label` | `<Text variant="label">` | Spaced capitals: the wordmark and rare labels |
| `type-nav` | | Navigation links (14 px) |

- **Separate level and size:** `Heading` takes `as` (h1 to h4) for the document outline and `size` for appearance.
- **Emphasis:** inside a heading, use `<em>`, which renders Bodoni Moda italic. Never switch typeface for emphasis.

## Navigation

The header is a floating lavender liquid-glass pill (`.nav-surface`); the upload panel uses the same material (`.glass-panel`), and pill controls on glass use `.glass-pill` / `.glass-pill-raised`:
- **Material:** translucent lavender gradients with a soft top sheen, a 16 px backdrop blur, a delicate lavender ring, a white inner highlight and a lavender-tinted shadow (CSS approximation of liquid glass, not an Apple material). Dark mode uses a deep violet version. It falls back to a solid surface without `backdrop-filter` support or with `prefers-reduced-transparency`.
- **Layout:** the wordmark in spaced capitals on the left; Home, Research, Models, Demo and GitHub on the right. The links are pills with a soft wash on hover, and the current page gets a paper pill.
- **Small screens (below 768 px):** a menu button opens a denser panel (`.nav-surface-dense`) that overlays the page. It closes on Escape, on an outside press and on navigation.
- **Space:** the sticky strip reserves `--header-height` (5rem) and is transparent; only the bar takes pointer events.

## Accessibility and motion

- A skip link is the first focusable element. A single `:focus-visible` ring (lavender) is used everywhere.
- On a route change, the page jumps to the top and focus moves to `<main>`. Links to `#sections` scroll smoothly and focus the section; the sticky header offset comes from `scroll-padding-top`.
- `prefers-reduced-motion` turns off smooth scrolling, transitions and the hero footage, which falls back to its poster still.

## Content rules

- **No hand-typed research numbers.** Every figure must come from the frozen files in the parent repository and carry a `SourceNote` naming the file.
- **No derived statistics.** No averaged seeds, no averaged thresholds, no new intervals.
- **Visitor predictions are never shown as evaluation results.** The Demo page keeps this boundary visible.
- **Stage numbers belong to the Research, Models and Demo pages**, never to the demo's model selector, which uses descriptive names (`src/lib/pipelines.ts`).
- **Describe what the demo actually runs.** Specialist6 (Stage 4) is the default; Stage 3 is one of three options. Any page that describes "the pipeline" must say which configuration it means.
- **Media:** only footage and images we own or hold a licence for. Never dataset images (Kaggle, Oxford 102, Caltech-256).
- **Licences:** the code is MIT; images are not, and each keeps its own licence (see `src/assets/README.md` and the footer's Image credits).
