/*
 * Scene: cosmos meadow (TEMPORARY still image).
 *
 * Source: "Fujiwara Palace, Cosmos Field 2023" by Naokijp (own work),
 * Wikimedia Commons, licensed CC BY 4.0. Verified on the file page and via
 * the Commons API (LicenseShortName "CC BY 4.0", AttributionRequired true,
 * no restriction templates). Original: 5375x3583 JPEG,
 * SHA-1 e5137261ca897d614ff33b0854acf5bbf9c66df6.
 *
 * Changes: cropped (portrait variant), resized, colour-graded towards pastel
 * (saturation 0.74, shadows lifted) and a graduated blur on the distant
 * field. Encoded as AVIF, WebP and JPEG.
 *
 * Replace with licensed looping meadow footage when available; keep the
 * still as the poster and mobile image.
 */
import type { BotanicalScene } from '@/components/media/botanical-types'

import avif1280 from './cosmos-field-1280.avif'
import avif1920 from './cosmos-field-1920.avif'
import avif2560 from './cosmos-field-2560.avif'
import jpg1280 from './cosmos-field-1280.jpg'
import jpg1920 from './cosmos-field-1920.jpg'
import jpg2560 from './cosmos-field-2560.jpg'
import webp1280 from './cosmos-field-1280.webp'
import webp1920 from './cosmos-field-1920.webp'
import webp2560 from './cosmos-field-2560.webp'
import pAvif720 from './cosmos-field-portrait-720.avif'
import pAvif1080 from './cosmos-field-portrait-1080.avif'
import pAvif1440 from './cosmos-field-portrait-1440.avif'
import pJpg720 from './cosmos-field-portrait-720.jpg'
import pJpg1080 from './cosmos-field-portrait-1080.jpg'
import pJpg1440 from './cosmos-field-portrait-1440.jpg'
import pWebp720 from './cosmos-field-portrait-720.webp'
import pWebp1080 from './cosmos-field-portrait-1080.webp'
import pWebp1440 from './cosmos-field-portrait-1440.webp'

export const cosmosField: BotanicalScene = {
  id: 'cosmos-field',
  temporary: true,
  image: {
    avif: `${avif1280} 1280w, ${avif1920} 1920w, ${avif2560} 2560w`,
    webp: `${webp1280} 1280w, ${webp1920} 1920w, ${webp2560} 2560w`,
    jpg: `${jpg1280} 1280w, ${jpg1920} 1920w, ${jpg2560} 2560w`,
    fallback: jpg1920,
    width: 2560,
    height: 1707,
    position: '50% 62%',
    placeholder:
      'data:image/webp;base64,UklGRtIAAABXRUJQVlA4IMYAAADQBACdASogABUAPu1irE+ppSQiMBgIATAdiWMAqRUgIMgL+lfo8F0qJyN6RphoWAD+V1hKpWk+rHglX9Qv7RkT8OvDhv4/+XYcfEMhN9D+vCeuUtQXdyVRJ4AwMFpk8aLZuETAlEKmz7VU1JiYLmUxmDjJ2Yseuz2fMmzbcHrvGgt8EuG/dUw+G6C+LvB9CWyD+HR2t7HMISK7f5YG8KcDylrT4nW869T7ARqFdF/Sc7JeeZQxm2tQYuxCygf0uHZ6HXyoAAA=',
  },
  mobileImage: {
    avif: `${pAvif720} 720w, ${pAvif1080} 1080w, ${pAvif1440} 1440w`,
    webp: `${pWebp720} 720w, ${pWebp1080} 1080w, ${pWebp1440} 1440w`,
    jpg: `${pJpg720} 720w, ${pJpg1080} 1080w, ${pJpg1440} 1440w`,
    fallback: pJpg720,
    width: 1440,
    height: 2561,
    position: '50% 50%',
    placeholder:
      'data:image/webp;base64,UklGRoABAABXRUJQVlA4IHQBAABQCQCdASogADkAPu1oqU+ppiOiLBqrMTAdiUAYbPh1K9sEVJuH6YNp1Qd+VdGfR5Q2aBxQn7LMD+WamVQotXF5eF0qsJZNW8+Z0I66Dcv4fEbWAAD++qgLtzNe3nWf6pn4wljNUjMSQBtcR78AFZwUHxHsVRvxgEK+KDQ54QN2i+pD3w81Ca5K1ahyQjXpGd7PxEFUTG7bke1i53p7EnR1o98l1OsEtSMRo+ANlxyFlIFKKgMr/De88hhuGC4wqDUSDv0me07ilKj37ZrOuQTSqCHxQU2ed8iQTLV8dgI4fmJxBoq84NWpTN0zt1ErHW69+A7V2vyzL8IxTiRmU4YuzAk7bU8YTg2sR/LBqL5ysTmVOYcdIGBzsRVynqeQQdrZRaMA9rxtZZXZ5Xlc8xiQ7+NSbvNinLkgCaJS21L1inZcJiExvCvOFv0vKr6zrv8VshkMHaKWFTnslHZiWVhlO1cvq7R9l1qAYV/p1UzRtL+7wAA=',
  },
  // TODO(media): add licensed, seamlessly looping meadow footage here.
  video: undefined,
  credit: {
    title: 'Fujiwara Palace, Cosmos Field 2023',
    author: 'Naokijp',
    sourceUrl: 'https://commons.wikimedia.org/wiki/File:Fujiwara_Palace,_Cosmos_Field_2023.jpg',
    licence: 'CC BY 4.0',
    licenceUrl: 'https://creativecommons.org/licenses/by/4.0/',
    changes: 'cropped, resized, colour-graded and softened',
  },
}
