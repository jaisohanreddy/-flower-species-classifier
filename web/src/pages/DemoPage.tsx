import { ArrowRightIcon } from '@phosphor-icons/react'
import { GATE, STAGE3 } from '@/content/research'
import { pageTitle } from '@/lib/site'
import { PageIntro } from '@/components/content/PageIntro'
import { SourceNote } from '@/components/content/SourceNote'
import { PipelineDiagram } from '@/components/research/Diagrams'
import { Button } from '@/components/ui/Button'
import { Container } from '@/components/ui/Container'
import { Heading } from '@/components/ui/Heading'

const OUTPUTS = [
  { title: 'Not a flower', body: `Gate score below ${GATE.threshold}.` },
  { title: 'Unknown flower', body: `Passed the gate; softmax entropy above ${STAGE3.entropyThreshold}.` },
  { title: 'Species', body: 'Daisy, dandelion, rose, sunflower or tulip, with the score for every class.' },
] as const

export function DemoPage() {
  return (
    <>
      <title>{pageTitle('Demo')}</title>

      <PageIntro title="Demo">
        <div className="flex flex-wrap items-center gap-3">
          <Button to="/" icon={<ArrowRightIcon className="size-4" />}>
            Classify an image
          </Button>
          <p className="type-small text-ink-soft">
            Runs on the home page, against the models on this computer.
          </p>
        </div>
      </PageIntro>

      <Container className="grid gap-12 pb-8">
        <section aria-labelledby="demo-pipeline" className="grid gap-5">
          <Heading id="demo-pipeline" size="sm">
            Pipeline
          </Heading>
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
          <SourceNote paths={['open_set.py', 'gate_threshold.json', 'open_set_data/stage3/open_set_config.json']} />
        </section>

        <section aria-labelledby="demo-reading" className="grid gap-4">
          <Heading id="demo-reading" size="sm">
            Limitations
          </Heading>
          <ul className="type-body grid max-w-[68ch] list-disc gap-2 pl-5 marker:text-rose">
            <li>Scores are softmax outputs, not calibrated probabilities.</li>
            <li>Look-alike species (for example daisy-like flowers) are often given a supported name.</li>
            <li>Photos where the flower is small or incidental are more often rejected by the gate.</li>
            <li>A prediction on one upload is not a research result; published figures come from fixed test sets.</li>
          </ul>
        </section>
      </Container>
    </>
  )
}
