import { cosmosField } from '@/assets/backgrounds/cosmos-field'
import { FLOWER_HEADS } from '@/assets/meadow-flowers'
import type { MediaCredit } from '@/components/media/botanical-types'

export interface CreditEntry {
  role: string
  credit: MediaCredit
}

/**
 * Every image shown on the site, each under its own licence. Rendered by
 * ImageCredits in the footer; keep in sync with src/assets/README.md.
 */
export const IMAGE_CREDITS: readonly CreditEntry[] = [
  { role: 'Meadow photograph', credit: cosmosField.credit },
  ...FLOWER_HEADS.map((head) => ({ role: 'Flower cut-out', credit: head.credit })),
]
