import { ArrowDownIcon, ArrowRightIcon } from '@phosphor-icons/react'
import type { ReactNode } from 'react'
import { cn } from '@/lib/cn'
import { SourceNote } from '@/components/content/SourceNote'

interface FlowStep {
  title: string
  detail: string
  /** Outcome that leaves the pipeline at this step. */
  exit?: string
  /** Outcome when the image passes the last step. */
  final?: string
  /** Draws the step with the accent tint (the main model). */
  emphasis?: boolean
}

interface FlowDiagramProps {
  steps: readonly FlowStep[]
  caption: ReactNode
  sources: readonly string[]
}

/**
 * A left-to-right flow on wide screens and top-to-bottom on narrow ones.
 * Each step is a list item, so the order reads correctly without the arrows.
 */
function FlowDiagram({ steps, caption, sources }: FlowDiagramProps) {
  return (
    <figure className="min-w-0">
      <ol className="grid gap-2 lg:grid-cols-5 lg:gap-0">
        {steps.map((step, i) => (
          <li key={step.title} className="flex flex-col items-stretch lg:flex-row">
            <div className="flex min-w-0 flex-1 flex-col">
              <div className={cn('rounded-surface border p-4 lg:min-h-[8.5rem]', step.emphasis ? 'border-accent/40 bg-accent-soft/60' : 'border-line bg-paper-raised/80')}>
                <p className="type-small font-semibold text-ink">{step.title}</p>
                <p className="type-caption mt-1 text-ink-soft">{step.detail}</p>
              </div>
              {step.exit ? (
                <div className="mt-2 flex flex-wrap items-center gap-2 pl-4 lg:justify-center lg:pl-0">
                  <ArrowDownIcon aria-hidden="true" className="size-3.5 text-ink-muted" />
                  <span className="type-caption rounded-full bg-mist px-2.5 py-1 font-medium text-ink">{step.exit}</span>
                  {step.final ? (
                    <>
                      <span className="type-caption text-ink-muted">or</span>
                      <span className="type-caption rounded-full bg-accent-soft px-2.5 py-1 font-medium text-ink">{step.final}</span>
                    </>
                  ) : null}
                </div>
              ) : null}
            </div>
            {i < steps.length - 1 ? (
              <div aria-hidden="true" className="flex items-center justify-center py-1 lg:self-start lg:px-1.5 lg:py-0 lg:pt-14">
                <ArrowDownIcon className="size-4 text-ink-muted lg:hidden" />
                <ArrowRightIcon className="hidden size-4 text-ink-muted lg:block" />
              </div>
            ) : null}
          </li>
        ))}
      </ol>
      <figcaption className="type-caption mt-3 text-ink-soft">{caption}</figcaption>
      <SourceNote paths={sources} className="mt-1.5" />
    </figure>
  )
}

/** Stage 3's three-way decision in open_set.py, as run by predict.py --open-set. */
const STAGE3_STEPS: readonly FlowStep[] = [
  { title: 'Input image', detail: 'Pillow validates the file.' },
  { title: 'Preprocessing', detail: 'TensorFlow decode, EXIF rotation, bilinear resize to 128 × 128. Pixels stay 0–255.' },
  { title: 'Flower gate', detail: 'Binary MobileNetV2 with a sigmoid output. Rejected below 0.8841.', exit: 'Not a flower' },
  { title: 'Fine-tuned MobileNetV2', detail: 'Five-class softmax: daisy, dandelion, rose, sunflower, tulip.', emphasis: true },
  { title: 'Open-set decision', detail: 'Unknown if the softmax entropy is above 0.9291; otherwise the top class.', exit: 'Unknown flower', final: 'Species' },
]

/** The layers of flower_mobilenet_finetuned.keras, from train_mobilenet*.py. */
const MODEL_STEPS: readonly FlowStep[] = [
  { title: 'Input', detail: '128 × 128 × 3, pixels 0–255.' },
  { title: 'Rescaling', detail: 'x / 127.5 − 1, the [−1, 1] range MobileNetV2 expects. Saved inside the model.' },
  { title: 'MobileNetV2 base', detail: 'ImageNet weights. Frozen below block_14_expand, fine-tuned above it; BatchNorm stays frozen.', emphasis: true },
  { title: 'Pooling + dropout', detail: 'Global average pooling to a 1,280-d vector, then Dropout 0.2.' },
  { title: 'Dense 5, softmax', detail: 'One probability per class, in the order of classes.json.' },
]

/** Stage 3: the pipeline open_set.py implements. One of the demo's three options. */
export function PipelineDiagram() {
  return (
    <FlowDiagram
      steps={STAGE3_STEPS}
      caption={
        <>
          The Stage 3 pipeline in <code className="font-mono">open_set.py</code>, run by{' '}
          <code className="font-mono">predict.py --open-set</code>. The demo offers it as one of three
          configurations; its default is the Stage 4 Specialist6 model, which rejects on a different score.
        </>
      }
      sources={['open_set.py', 'predict.py', 'gate_threshold.json', 'open_set_data/stage3/open_set_config.json']}
    />
  )
}

/** The final classifier on its own. */
export function ModelDiagram() {
  return (
    <FlowDiagram
      steps={MODEL_STEPS}
      caption={
        <>
          Saved as <code className="font-mono">flower_mobilenet_finetuned.keras</code>.
        </>
      }
      sources={['train_mobilenet.py', 'train_mobilenet_finetune.py', 'classes.json']}
    />
  )
}
