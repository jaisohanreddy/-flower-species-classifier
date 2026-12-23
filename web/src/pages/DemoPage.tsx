import { ArrowRightIcon } from '@phosphor-icons/react'
import {
  GATE,
  SPECIALIST6_LIVE,
  STAGE3,
  STAGE4_LIMITATION_SOURCES,
  STAGE4_LIMITATIONS,
} from '@/content/research'
import { STATIC_DEPLOYMENT } from '@/lib/deployment'
import { pageTitle } from '@/lib/site'
import { PageIntro } from '@/components/content/PageIntro'
import { SourceNote } from '@/components/content/SourceNote'
import { PipelineDiagram } from '@/components/research/Diagrams'
import { Button } from '@/components/ui/Button'
import { Container } from '@/components/ui/Container'
import { Heading } from '@/components/ui/Heading'

/**
 * The three configurations the demo can run. Each rejects on its own score
 * against its own frozen threshold, so none of the numbers below is shared
 * between them.
 */
const CONFIGURATIONS = [
  {
    name: 'Specialist6',
    stage: 'Stage 4 · the demo’s default',
    chain: 'The flower gate, then a six-class model whose sixth class is “other flower”, trained on other species.',
    rejects: `Not a flower below ${GATE.threshold}. Another flower species when P(other) is above ${SPECIALIST6_LIVE.pOtherThreshold}, the threshold calibrated for seed ${SPECIALIST6_LIVE.seed}; thresholds are per seed and never averaged.`,
    sources: ['gate_threshold.json', SPECIALIST6_LIVE.source],
  },
  {
    name: 'Fine-tuned MobileNetV2',
    stage: 'Stage 3',
    chain: 'The flower gate, then the five-class fine-tuned MobileNetV2.',
    rejects: `Not a flower below ${GATE.threshold}. Too uncertain to name a species when the softmax entropy is above ${STAGE3.entropyThreshold}. This model has no “other” class, only a confidence measure.`,
    sources: ['gate_threshold.json', 'open_set_data/stage3/open_set_config.json'],
  },
  {
    name: 'Augmented CNN',
    stage: 'Five-class baseline',
    chain: 'A CNN trained from scratch with augmentation. No flower gate.',
    rejects: 'Nothing is ever rejected. Every image receives one of the five species, including photographs with no flower in them.',
    sources: ['train.py', 'results/evaluation_cnn.json'],
  },
] as const

const OUTPUTS = [
  {
    title: 'Not a flower',
    body: `The flower gate scored below ${GATE.threshold}. The Augmented CNN has no gate, so it never returns this.`,
  },
  {
    title: 'Not a supported species',
    body: `Past the gate, then rejected by that model’s own rule: P(other) above ${SPECIALIST6_LIVE.pOtherThreshold} for Specialist6, softmax entropy above ${STAGE3.entropyThreshold} for the fine-tuned MobileNetV2. The Augmented CNN has no rejection step.`,
  },
  {
    title: 'Species',
    body: 'Daisy, dandelion, rose, sunflower or tulip, with the score for every class.',
  },
] as const

/** True of every configuration. */
const SHARED_LIMITATIONS = [
  'Scores are softmax outputs, not calibrated probabilities.',
  'Look-alike species (for example daisy-like flowers) are often given a supported name.',
  'Photos where the flower is small or incidental are more often rejected by the gate.',
  'A prediction on one upload is not a research result; published figures come from fixed test sets.',
] as const

export function DemoPage() {
  return (
    <>
      <title>{pageTitle('Demo')}</title>

      <PageIntro title="Demo">
        <div className="grid gap-4">
          <div className="flex flex-wrap items-center gap-3">
            <Button to="/" icon={<ArrowRightIcon className="size-4" />}>
              {STATIC_DEPLOYMENT ? 'See the upload panel' : 'Classify an image'}
            </Button>
            <p className="type-small max-w-[56ch] text-ink-soft">
              The upload panel is on the home page. Live classification needs a local copy of the
              project, with its inference API running on the same computer. The public website shows
              the research and the interface but sends no images anywhere.
            </p>
          </div>
          <p className="type-body max-w-[68ch]">
            {STATIC_DEPLOYMENT ? (
              <>
                Locally, the demo runs <span className="font-medium text-ink">Specialist6</span> by
                default, and two earlier models can be selected for comparison.
              </>
            ) : (
              <>
                The demo runs <span className="font-medium text-ink">Specialist6</span>, the Stage 4
                model, by default. Two earlier models can be selected beside the upload panel for
                comparison.
              </>
            )}{' '}
            Each one decides differently, so the same photograph can get different answers.
          </p>
        </div>
      </PageIntro>

      <Container className="grid gap-12 pb-8">
        <section aria-labelledby="demo-configurations" className="grid gap-5">
          <Heading id="demo-configurations" size="sm">
            Three configurations
          </Heading>
          <ul className="grid gap-4 md:grid-cols-3">
            {CONFIGURATIONS.map((c) => (
              <li key={c.name} className="grid gap-2 rounded-surface border border-line bg-paper-raised/70 p-5">
                <p className="type-caption font-medium tracking-wide text-ink-muted uppercase">{c.stage}</p>
                <p className="font-medium text-ink">{c.name}</p>
                <p className="type-small">{c.chain}</p>
                <p className="type-small text-ink-soft">{c.rejects}</p>
                <SourceNote paths={c.sources} className="mt-1" />
              </li>
            ))}
          </ul>
        </section>

        <section aria-labelledby="demo-pipeline" className="grid gap-5">
          <Heading id="demo-pipeline" size="sm">
            Stage 3 pipeline
          </Heading>
          <p className="type-body max-w-[68ch]">
            The chain behind the fine-tuned MobileNetV2 option. Specialist6 runs the same gate and
            the same preprocessing, then a six-class model and a P(other) threshold in place of the
            entropy step.
          </p>
          <PipelineDiagram />
        </section>

        <section aria-labelledby="demo-answers" className="grid gap-5">
          <Heading id="demo-answers" size="sm">
            Outputs
          </Heading>
          <ul className="grid gap-4 md:grid-cols-3">
            {OUTPUTS.map((o) => (
              <li key={o.title} className="rounded-surface border border-line bg-paper-raised/70 p-5">
                <p className="font-medium text-ink">{o.title}</p>
                <p className="type-small mt-1.5">{o.body}</p>
              </li>
            ))}
          </ul>
          <SourceNote
            paths={[
              'open_set.py',
              'gate_threshold.json',
              'open_set_data/stage3/open_set_config.json',
              SPECIALIST6_LIVE.source,
            ]}
          />
        </section>

        <section aria-labelledby="demo-reading" className="grid gap-4">
          <Heading id="demo-reading" size="sm">
            Limitations
          </Heading>
          <ul className="type-body grid max-w-[68ch] list-disc gap-2 pl-5 marker:text-rose">
            {SHARED_LIMITATIONS.map((item) => (
              <li key={item}>{item}</li>
            ))}
          </ul>

          <Heading as="h3" size="sm" className="mt-4">
            Specialist6, the default
          </Heading>
          <p className="type-body max-w-[68ch]">
            Stage 4 rejects far more unseen species than Stage 3 does, but it carries its own
            caveats. These are the limitations recorded in its frozen evaluation report.
          </p>
          <ul className="type-body grid max-w-[68ch] list-disc gap-2 pl-5 marker:text-rose">
            {STAGE4_LIMITATIONS.map((item) => (
              <li key={item}>{item}</li>
            ))}
          </ul>
          <SourceNote paths={STAGE4_LIMITATION_SOURCES} />
        </section>
      </Container>
    </>
  )
}
