/**
 * Selector metadata and outcome wording.
 *
 * FALLBACK_PIPELINES exists only so the selector can render before
 * /api/models answers. The live response always wins: it is the source of
 * truth for the caution text, the disclosures and each model's availability.
 * These copies are kept deliberately short for that reason.
 *
 * Selector labels carry no stage numbers. Stage 3 / Stage 4 naming belongs to
 * the Research and Models pages, not to the demo.
 */
import type { Outcome, PipelineDescriptor, PipelineId } from '@/lib/predict-api'

export const DEFAULT_PIPELINE: PipelineId = 'specialist6'

/** Order the selector lists models in; mirrors config.PIPELINE_ORDER. */
export const PIPELINE_ORDER: readonly PipelineId[] = [
  'specialist6',
  'stage3_mobilenet',
  'augmented_cnn',
]

type FallbackDescriptor = Pick<
  PipelineDescriptor,
  'id' | 'display_name' | 'description' | 'rejection_capable' | 'pre_selection_caution'
>

export const FALLBACK_PIPELINES: readonly FallbackDescriptor[] = [
  {
    id: 'specialist6',
    display_name: 'Specialist6',
    description:
      "A flower gate, then a six-class model with an explicit 'other flower' class trained on other species.",
    rejection_capable: true,
    pre_selection_caution: null,
  },
  {
    id: 'stage3_mobilenet',
    display_name: 'Fine-tuned MobileNetV2',
    description:
      'A flower gate, then the fine-tuned five-class MobileNetV2, then entropy-based uncertainty rejection.',
    rejection_capable: true,
    pre_selection_caution: null,
  },
  {
    id: 'augmented_cnn',
    display_name: 'Augmented CNN (five-class baseline)',
    description:
      'A CNN trained from scratch with augmentation. Classifies every image as one of five species; it cannot reject anything.',
    rejection_capable: false,
    pre_selection_caution:
      'No flower gate and no rejection: every image receives one of five flower species, including photographs with no flower in them.',
  },
]

/**
 * The API's own live-prediction sentence, used to keep it out of the
 * limitations list because the panel already carries it as a heading. If the
 * backend ever rewords it, the match simply fails and the sentence appears in
 * the list instead — never lost.
 */
export const LIVE_PREDICTION_SENTENCE =
  'This is a live prediction on your image, not an evaluation result.'

function capitalise(value: string): string {
  return value.charAt(0).toUpperCase() + value.slice(1)
}

/**
 * Headline for a result.
 *
 * The two rejecting models reach "unknown_flower" by different mechanisms —
 * Specialist6 through an explicit 'other flower' class, the fine-tuned
 * MobileNetV2 through entropy-based uncertainty — so they never share wording,
 * even though they share the API's outcome value.
 */
export function outcomeHeading(
  pipeline: PipelineId,
  outcome: Outcome,
  species: string | null,
): string {
  if (outcome === 'species') return species ? capitalise(species) : 'A supported species'
  // Deliberately not "this is not a flower": the gate is a model with a known
  // false-rejection rate, so the claim is about what the gate recognised.
  if (outcome === 'non_flower') return 'The flower gate did not recognise a flower'
  return pipeline === 'specialist6'
    ? 'Another flower species'
    : 'Uncertain — not confidently one of the five'
}

/** Short label for the outcome, shown above the headline. */
export function outcomeLabel(outcome: Outcome): string {
  if (outcome === 'species') return 'Supported species'
  if (outcome === 'non_flower') return 'Rejected by the flower gate'
  return 'Not a supported species'
}
