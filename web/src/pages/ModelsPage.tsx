import { ArrowRightIcon } from '@phosphor-icons/react'
import {
  FINAL_MODEL,
  FIVE_CLASS_MODELS,
  GATE,
  KAGGLE,
  RESULT_SOURCES,
  SPECIALIST6_LIVE,
  STAGE3,
} from '@/content/research'
import { pageTitle } from '@/lib/site'
import { Notice } from '@/components/content/Notice'
import { PageIntro } from '@/components/content/PageIntro'
import { SourceNote } from '@/components/content/SourceNote'
import { ModelDiagram } from '@/components/research/Diagrams'
import { ResultBars } from '@/components/research/ResultBars'
import { Button } from '@/components/ui/Button'
import { Container } from '@/components/ui/Container'
import { Heading } from '@/components/ui/Heading'
import { Section } from '@/components/ui/Section'

/* Verified against the training scripts, predict.py, classes.json and results/evaluation_cnn.json. */
const SPECS = [
  ['Framework', 'TensorFlow / Keras (results produced with TensorFlow 2.22.0rc0, Python 3.14)'],
  ['Input', '128 × 128 RGB image'],
  ['Preprocessing', 'TensorFlow decode, EXIF rotation, bilinear resize; pixels 0–255, rescaled to [−1, 1] inside the model'],
  ['Base network', 'MobileNetV2, ImageNet weights, without its classification top'],
  ['Training', 'Phase 1: frozen base, Adam 1e-3, up to 30 epochs. Phase 2: fine-tune from block_14_expand, Adam 1e-5, up to 20 epochs. Early stopping on validation loss (patience 5)'],
  ['Augmentation', 'Flip, rotation, zoom, translation and contrast, on training images only'],
  ['Data', `${KAGGLE.total.toLocaleString('en-GB')} Kaggle images, stratified 70/15/15 split (seed 42), batches of 32`],
  ['Parameters', FINAL_MODEL.parameters.toLocaleString('en-GB')],
  ['Output', 'Softmax over daisy, dandelion, rose, sunflower, tulip'],
] as const

export function ModelsPage() {
  return (
    <>
      <title>{pageTitle('Models')}</title>

      <PageIntro
        title="Models"
        lede={
          <>
            Fine-tuned MobileNetV2. Classes: daisy, dandelion, rose, sunflower, tulip. Test accuracy{' '}
            <span className="font-medium text-ink">{(FINAL_MODEL.accuracy.value * 100).toFixed(1)}%</span> (648 images).
          </>
        }
      >
        <Notice title="Model weights are not distributed.">
          Licensing of the training data and ImageNet weights is unresolved. The training scripts train new
          models, but cannot guarantee bit-identical copies of the original checkpoints.
        </Notice>
      </PageIntro>

      <Section spacing="tight" aria-labelledby="architecture-title">
        <Container>
          <Heading id="architecture-title" size="md">
            Architecture
          </Heading>
          <div className="mt-6">
            <ModelDiagram />
          </div>
        </Container>
      </Section>

      <Section divided spacing="tight" aria-labelledby="comparison-title">
        <Container>
          <Heading id="comparison-title" size="md">
            Model comparison
          </Heading>
          <div className="mt-6">
            <ResultBars
              title="Test accuracy, same 648 images (95% Wilson interval beside each value)"
              models={FIVE_CLASS_MODELS}
              highlight={FINAL_MODEL.id}
              sources={RESULT_SOURCES}
            />
          </div>
        </Container>
      </Section>

      <Section divided spacing="tight" aria-labelledby="specs-title">
        <Container>
          <Heading id="specs-title" size="md">
            Technical specifications
          </Heading>
          <dl className="mt-6 grid max-w-4xl gap-x-8 sm:grid-cols-[10rem_minmax(0,1fr)]">
            {SPECS.map(([term, value]) => (
              <div key={term} className="contents">
                <dt className="type-small border-t border-line pt-3 font-medium text-ink sm:pb-3">{term}</dt>
                <dd className="type-small pb-3 sm:border-t sm:border-line sm:pt-3">{value}</dd>
              </div>
            ))}
          </dl>
          <SourceNote
            paths={['train_mobilenet.py', 'train_mobilenet_finetune.py', 'flower_data.py', 'predict.py', 'results/evaluation_cnn.json']}
            className="mt-2"
          />
        </Container>
      </Section>

      <Section divided spacing="tight" aria-labelledby="open-set-title">
        <Container>
          <Heading id="open-set-title" size="md">
            Open-set recognition
          </Heading>
          <p className="type-body mt-4 max-w-[64ch]">
            <span className="font-medium text-ink">Stage 3</span> —{' '}
            <code className="font-mono text-[0.9em]">predict.py --open-set</code>: a flower gate rejects non-flowers (score below{' '}
            {GATE.threshold}); softmax entropy above {STAGE3.entropyThreshold} returns “unknown flower”.
          </p>
          <p className="type-body mt-3 max-w-[64ch]">
            <span className="font-medium text-ink">Stage 4</span> — Specialist6 keeps the same gate but
            replaces the entropy step with a six-class model whose sixth class is “other flower”,
            rejected when P(other) is above {SPECIALIST6_LIVE.pOtherThreshold} (seed{' '}
            {SPECIALIST6_LIVE.seed}; thresholds are per seed and never averaged). It is not part of{' '}
            <code className="font-mono text-[0.9em]">predict.py</code>; the local demo serves it by default.
          </p>
          <SourceNote
            paths={['gate_threshold.json', 'open_set_data/stage3/open_set_config.json', SPECIALIST6_LIVE.source]}
            className="mt-3"
          />
          <div className="mt-6">
            <Button to="/research#open-set" variant="secondary" icon={<ArrowRightIcon className="size-4" />}>
              Method and results
            </Button>
          </div>
        </Container>
      </Section>
    </>
  )
}
