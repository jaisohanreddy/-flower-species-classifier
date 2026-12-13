# Assets

Images and video imported by components (Vite fingerprints them at build time). Files that must keep a fixed URL go in `web/public/` instead.

Only media we own or hold a licence for. Record the source and licence of each file below. Never use dataset images (Kaggle Flowers Recognition, Oxford 102, Caltech-256).

## Licences: images versus code

- The website **code** is released under the MIT License (the repository's `LICENSE`).
- The **images** in this folder are **not** covered by the MIT License. Each is used under the licence listed below, and that licence travels with the file.
- The flower cut-outs are adaptations of photographs. Each is licensed under its source's licence, at the same version: a cut-out from a CC BY-SA 4.0 photograph is itself CC BY-SA 4.0, and one from a CC BY-SA 3.0 photograph is CC BY-SA 3.0.
- Every image is credited on the site, under **Image credits and licences** in the footer, with its title, author, source link, licence link and the changes made. Credit data lives in `src/assets/*/index.ts` and `src/lib/image-credits.ts`.

## Meadow photograph

| Files | Source | Author | Licence | Changes | Status |
|---|---|---|---|---|---|
| `backgrounds/cosmos-field/*` | [Wikimedia Commons: "Fujiwara Palace, Cosmos Field 2023"](https://commons.wikimedia.org/wiki/File:Fujiwara_Palace,_Cosmos_Field_2023.jpg) (original 5375×3583 JPEG, SHA-1 `e5137261ca897d614ff33b0854acf5bbf9c66df6`, taken 2023-10-25) | Naokijp (own work) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Attribution required; shown in the site footer | Cropped (9:16 portrait variant at 720, 1080 and 1440 px wide), resized, colour-graded towards pastel (saturation ×0.74, shadows lifted), graduated blur on the distant field; AVIF, WebP and JPEG encodes | **Temporary.** A still image standing in for licensed looping footage |

The licence was checked on the file page and through the Commons API on 2026-12-13: `LicenseShortName` is "CC BY 4.0", `AttributionRequired` is true, and the page has no restriction templates (such as personality rights or trademark templates). A few distant visitors appear near the horizon; they are a few pixels tall and not identifiable at any rendered size.

## Meadow flower heads (`meadow-flowers/`)

Transparent flower heads for the interactive meadow. Commons has no usable ready-made transparent photographs of these flowers, so each was cut out for this site from a photograph taken against a simple background.

**Changes to every source:** cropped; flower cut out from its background with a colour key; edge colours cleaned; colour-graded towards pastel to match the meadow photograph (saturation ×0.74, shadows lifted); resized to 360 px; encoded as WebP with transparency. The process is reproducible with `web/scripts/cut-flower-heads.mjs` (not part of the build).

| File | Species | Source file (Wikimedia Commons) | Author | Licence of source and of our cut-out | Source SHA-1 |
|---|---|---|---|---|---|
| `pink-cosmos-front.webp` | *Cosmos bipinnatus* | [Cosmos Bipinnatus detalle de la flor.png](https://commons.wikimedia.org/wiki/File:Cosmos_Bipinnatus_detalle_de_la_flor.png) | Mikecrespo (own work) | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) | `c32ac98bd1b5…` |
| `pink-cosmos-underside.webp` | *Cosmos bipinnatus* | [Low angle view of Cosmos bipinnatus against blue sky 01.jpg](https://commons.wikimedia.org/wiki/File:Low_angle_view_of_Cosmos_bipinnatus_against_blue_sky_01.jpg) | A S M Jobaer (own work) | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) | `b4d1a4aa737c…` |
| `white-cosmos-front.webp` | *Cosmos bipinnatus* | [White Cosmos.jpg](https://commons.wikimedia.org/wiki/File:White_Cosmos.jpg) | WI-Photos (own work) | [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/) (no conditions; credited as a courtesy) | `ae45dcd6b45c…` |
| `white-cosmos-sonata.webp` | *Cosmos bipinnatus* 'Sonata White' | [Cosmos bipinnatus "Sonata White".jpg](https://commons.wikimedia.org/wiki/File:Cosmos_bipinnatus_%22Sonata_White%22.jpg) | Julie Anne Workman (own work) | [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/) | `7cbf745db60f…` |
| `knautia-lavender-a.webp` | *Knautia arvensis* (field scabious) | [Knautia arvensis20170711 8383.jpg](https://commons.wikimedia.org/wiki/File:Knautia_arvensis20170711_8383.jpg) | Bff (own work) | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) | `b54241057458…` |
| `knautia-lavender-b.webp` | *Knautia arvensis* (field scabious) | [Knautia arvensis20170711 8389.jpg](https://commons.wikimedia.org/wiki/File:Knautia_arvensis20170711_8389.jpg) | Bff (own work) | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) | `648ec8fe3872…` |
| `nigella-powder-blue.webp` | *Nigella damascena* (love-in-a-mist) | [Nigella Damascena.jpg](https://commons.wikimedia.org/wiki/File:Nigella_Damascena.jpg) | Neiltond (own work) | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) | `3d9d61ffd309…` |

All seven were verified through the Commons API on 2026-12-13 (licence, author, credit, attribution flag, and page templates). None carries personality-rights, trademark, deletion or other restriction templates.

**Considered and not used:** "Blue Flower Transparent Background.png" (hue-shifted, so the colour is not real); "Blue Flower.png" (an illustration); "Pink AIflower.png" (AI-generated); "Daisy.png" (not a cosmos); "Cosmos bipinnatus.png" by Afanasovich (busy background with a hand); "Reaching for the Sky" by Susanne Nilsson (could not be cut out cleanly); "Trying to reach the sky" by Rosana Prada (cut-out had ragged edges, dropped at review).
