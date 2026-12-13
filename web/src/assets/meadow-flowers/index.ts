/*
 * Photographic flower heads for the interactive meadow (MeadowFlora).
 *
 * Each file is a transparent cut-out made for this site from a Wikimedia
 * Commons photograph. Licences were verified on each file page and through
 * the Commons API (2026-12-13). Every cut-out is an adaptation and stays
 * under its source's licence (CC BY-SA cut-outs are themselves CC BY-SA, at
 * the same version as the source). These images are NOT covered by the MIT
 * licence of the website code. Full details: src/assets/README.md.
 *
 * Changes made to every source: cropped, flower cut out from its background
 * with a colour key, edge colours cleaned, colour-graded towards pastel to
 * match the meadow photograph (saturation x0.74, shadows lifted), resized
 * and encoded as WebP with transparency.
 */
import type { MediaCredit } from '@/components/media/botanical-types'

import knautiaA from './knautia-lavender-a.webp'
import knautiaB from './knautia-lavender-b.webp'
import nigella from './nigella-powder-blue.webp'
import pinkFront from './pink-cosmos-front.webp'
import pinkUnderside from './pink-cosmos-underside.webp'
import whiteFront from './white-cosmos-front.webp'
import whiteSonata from './white-cosmos-sonata.webp'

export type FlowerKind = 'cosmos' | 'scabious' | 'nigella'

export interface FlowerHead {
  id: string
  src: string
  width: number
  height: number
  kind: FlowerKind
  /** Where the stem meets the head, as fractions of the image (0..1). */
  anchor: { x: number; y: number }
  /** Relative frequency in the meadow. */
  weight: number
  /** Per-head tone adjustment so every cut-out sits naturally in the photograph. */
  tone: string
  credit: MediaCredit
}

const CHANGES = 'cropped, cut out from the background, colour-graded and resized'
const BY_SA_4 = { licence: 'CC BY-SA 4.0', licenceUrl: 'https://creativecommons.org/licenses/by-sa/4.0/' }
const BY_SA_3 = { licence: 'CC BY-SA 3.0', licenceUrl: 'https://creativecommons.org/licenses/by-sa/3.0/' }
const CC0 = { licence: 'CC0 1.0', licenceUrl: 'https://creativecommons.org/publicdomain/zero/1.0/' }

export const FLOWER_HEADS: readonly FlowerHead[] = [
  {
    id: 'pink-cosmos-front', src: pinkFront, width: 360, height: 318, kind: 'cosmos',
    anchor: { x: 0.487, y: 0.529 }, weight: 0.19, tone: 'saturate(0.82) brightness(1.03)',
    credit: { title: 'Cosmos Bipinnatus detalle de la flor', author: 'Mikecrespo',
      sourceUrl: 'https://commons.wikimedia.org/wiki/File:Cosmos_Bipinnatus_detalle_de_la_flor.png', ...BY_SA_4, changes: CHANGES },
  },
  {
    id: 'pink-cosmos-underside', src: pinkUnderside, width: 360, height: 295, kind: 'cosmos',
    anchor: { x: 0.348, y: 1 }, weight: 0.18, tone: 'saturate(0.8) brightness(1.06)',
    credit: { title: 'Low angle view of Cosmos bipinnatus against blue sky 01', author: 'A S M Jobaer',
      sourceUrl: 'https://commons.wikimedia.org/wiki/File:Low_angle_view_of_Cosmos_bipinnatus_against_blue_sky_01.jpg', ...BY_SA_4, changes: CHANGES },
  },
  {
    id: 'white-cosmos-front', src: whiteFront, width: 360, height: 287, kind: 'cosmos',
    anchor: { x: 0.443, y: 0.571 }, weight: 0.14, tone: 'brightness(1.02)',
    credit: { title: 'White Cosmos', author: 'WI-Photos',
      sourceUrl: 'https://commons.wikimedia.org/wiki/File:White_Cosmos.jpg', ...CC0, changes: CHANGES },
  },
  {
    id: 'white-cosmos-sonata', src: whiteSonata, width: 354, height: 360, kind: 'cosmos',
    anchor: { x: 0.473, y: 0.506 }, weight: 0.17, tone: 'brightness(1.1) contrast(0.88)',
    credit: { title: 'Cosmos bipinnatus "Sonata White"', author: 'Julie Anne Workman',
      sourceUrl: 'https://commons.wikimedia.org/wiki/File:Cosmos_bipinnatus_%22Sonata_White%22.jpg', ...BY_SA_3, changes: CHANGES },
  },
  {
    id: 'knautia-lavender-a', src: knautiaA, width: 339, height: 360, kind: 'scabious',
    anchor: { x: 0.299, y: 1 }, weight: 0.11, tone: 'brightness(1.06)',
    credit: { title: 'Knautia arvensis20170711 8383', author: 'Bff',
      sourceUrl: 'https://commons.wikimedia.org/wiki/File:Knautia_arvensis20170711_8383.jpg', ...BY_SA_4, changes: CHANGES },
  },
  {
    id: 'knautia-lavender-b', src: knautiaB, width: 286, height: 360, kind: 'scabious',
    anchor: { x: 0.04, y: 0.55 }, weight: 0.1, tone: 'brightness(1.06)',
    credit: { title: 'Knautia arvensis20170711 8389', author: 'Bff',
      sourceUrl: 'https://commons.wikimedia.org/wiki/File:Knautia_arvensis20170711_8389.jpg', ...BY_SA_4, changes: CHANGES },
  },
  {
    id: 'nigella-powder-blue', src: nigella, width: 360, height: 190, kind: 'nigella',
    anchor: { x: 0.576, y: 1 }, weight: 0.11, tone: 'brightness(1.04)',
    credit: { title: 'Nigella Damascena', author: 'Neiltond',
      sourceUrl: 'https://commons.wikimedia.org/wiki/File:Nigella_Damascena.jpg', ...BY_SA_4, changes: CHANGES },
  },
]
