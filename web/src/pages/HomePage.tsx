import { useEffect, useRef, useState } from 'react'
import { Link } from 'react-router'
import { InfoIcon } from '@phosphor-icons/react'
import { usePrediction } from '@/hooks/usePrediction'
import { usePrefersReducedMotion } from '@/hooks/usePrefersReducedMotion'
import { DEFAULT_PIPELINE } from '@/lib/pipelines'
import type { PipelineId } from '@/lib/predict-api'
import { LOCAL_SETUP_PATH, STATIC_DEPLOYMENT } from '@/lib/deployment'
import { pageTitle, repositoryHref } from '@/lib/site'
import { ModelSelector } from '@/components/demo/ModelSelector'
import { PredictionPanel } from '@/components/demo/PredictionPanel'
import { HomeHero } from '@/components/sections/HomeHero'
import { SourceNote } from '@/components/content/SourceNote'
import { Container } from '@/components/ui/Container'
import { Heading } from '@/components/ui/Heading'
import { Section } from '@/components/ui/Section'

/* Results from README.md and FINAL_PROJECT_REPORT.md; see the Research page for intervals and sources. */
const STAGES = [
  {
    step: '1',
    title: 'Five-class classifier',
    anchor: 'baselines',
    built: 'CNN from scratch, CNN with augmentation, frozen MobileNetV2, fine-tuned MobileNetV2. One fixed split.',
    measured: 'Test accuracy 67.9% → 86.1%.',
  },
  {
    step: '2',
    title: 'Flower gate',
    anchor: 'flower-gate',
    built: 'Binary MobileNetV2. Threshold set on validation for 5% flower rejection.',
    measured: 'Test: 4.78% of flowers rejected, 0.24% of non-flowers accepted.',
  },
  {
    step: '3',
    title: 'Unknown-flower rejection',
    anchor: 'unknown-flower-rejection',
    built: 'Softmax entropy, selected from five scores on validation.',
    measured: '17.7% of unseen test species rejected.',
  },
  {
    step: '4',
    title: 'Outlier exposure',
    anchor: 'outlier-exposure',
    built: 'Six-class model with an "other flower" class against a matched five-class control. 3 seeds; protocol fixed before training.',
    measured: 'Fresh unseen species rejected: 93.5–94.3% vs 18.5–22.9%. Accepted-species accuracy about 2.5 points lower.',
  },
] as const

const PRACTICES = [
  'Thresholds and methods chosen on validation; each test set evaluated once',
  'SHA-256 checksums on every image, versioned data-role manifests',
  'Duplicate and near-duplicate audit across splits',
  'Confidence intervals, paired tests and species-level bootstrap',
  'Predeclared protocol and failure rule for the final experiment',
  // The research-code suite recorded in RELEASE_AUDIT.md (76 passed, 2 skipped
  // without the dataset and models). The API's own tests are counted separately.
  '78 research-code tests; 76 run without the dataset or trained weights',
] as const

/**
 * Shown under the upload panel on the public static build, in place of the
 * model selector, before any upload. On the upload panel's glass so it stays
 * legible over the meadow photograph in both colour schemes.
 */
function LocalOnlyNotice() {
  return (
    <p className="glass-panel type-small flex w-full max-w-xl items-start gap-2 rounded-surface px-4 py-3 text-left text-ink">
      <InfoIcon aria-hidden="true" className="mt-0.5 size-4 shrink-0" />
      <span>
        Live classification runs only on a local copy of the project. Here, your image is previewed
        in the browser and is not uploaded or classified.{' '}
        <a
          href={repositoryHref(LOCAL_SETUP_PATH)}
          target="_blank"
          rel="noopener noreferrer"
          className="font-medium underline decoration-line-strong underline-offset-4 transition-colors duration-300 hover:text-accent-strong hover:decoration-accent"
        >
          Why classification is local only
          <span className="sr-only"> (opens in a new tab)</span>
        </a>
      </span>
    </p>
  )
}

export function HomePage() {
  const [file, setFile] = useState<File | null>(null)
  const [pipeline, setPipeline] = useState<PipelineId>(DEFAULT_PIPELINE)
  // The public static build has no inference API: no file is ever handed to
  // the prediction hook, so no request is made and no result is shown.
  const { state, retry } = usePrediction(STATIC_DEPLOYMENT ? null : file, pipeline)
  const resultRef = useRef<HTMLDivElement>(null)
  const reducedMotion = usePrefersReducedMotion()
  // Bring the first result for an image into view once; switching models
  // afterwards must not yank the page around.
  const scrolledRef = useRef(false)

  // Declared before the scroll effect so it runs first when the image changes.
  useEffect(() => {
    scrolledRef.current = false
  }, [file])

  useEffect(() => {
    if (state.status !== 'success' || scrolledRef.current) return
    scrolledRef.current = true
    resultRef.current?.scrollIntoView({
      behavior: reducedMotion ? 'auto' : 'smooth',
      block: 'start',
    })
  }, [state.status, reducedMotion])

  return (
    <>
      <title>{pageTitle()}</title>

      <HomeHero
        onImageChange={setFile}
        busy={state.status === 'loading'}
        uploadFooter={
          // No model can run on the public static build, so it offers no model choice.
          STATIC_DEPLOYMENT ? <LocalOnlyNotice /> : <ModelSelector value={pipeline} onChange={setPipeline} />
        }
      />

      {/* First opaque section: it slides over the fixed meadow. The wrapper
          carries the scroll target, because Section's props exclude `ref`. */}
      {state.status !== 'idle' ? (
        <div ref={resultRef}>
          <Section
            aria-labelledby="result-title"
            spacing="tight"
            className="relative border-t border-line bg-paper"
          >
            <Container>
              <Heading id="result-title" size="md">
                Your image
              </Heading>
              <div className="mt-8">
                <PredictionPanel state={state} onRetry={retry} />
              </div>
            </Container>
          </Section>
        </div>
      ) : null}

      {/* Opaque and positioned, so it slides over the fixed meadow. */}
      <Section aria-labelledby="stages-title" className="relative border-t border-line bg-paper">
        <Container width="wide">
          <Heading id="stages-title" size="md" className="max-w-2xl">
            Stages
          </Heading>
          <ol className="mt-12 grid gap-x-12 gap-y-10 md:grid-cols-2 lg:mt-14">
            {STAGES.map((stage) => (
              <li key={stage.anchor} className="border-t border-line pt-6">
                <h3 className="flex items-baseline gap-3 text-lg font-semibold">
                  <span className="font-display text-display-sm text-accent tabular" aria-hidden="true">{stage.step}</span>
                  <Link to={`/research#${stage.anchor}`} className="transition-colors duration-300 hover:text-accent-strong">
                    {stage.title}
                  </Link>
                </h3>
                <dl className="mt-3 grid gap-2 leading-relaxed">
                  <div>
                    <dt className="type-caption font-medium text-ink-muted">Built</dt>
                    <dd className="max-w-[56ch] text-ink-soft">{stage.built}</dd>
                  </div>
                  <div>
                    <dt className="type-caption font-medium text-ink-muted">Measured</dt>
                    <dd className="max-w-[56ch] font-medium text-ink">{stage.measured}</dd>
                  </div>
                </dl>
              </li>
            ))}
          </ol>

          <div className="mt-16 rounded-surface border border-line bg-paper-raised/60 p-6 md:p-8">
            <Heading as="h2" size="sm">
              Validation
            </Heading>
            <ul className="mt-5 grid gap-x-10 gap-y-3 sm:grid-cols-2 lg:grid-cols-3">
              {PRACTICES.map((p) => (
                <li key={p} className="type-small flex gap-2.5 text-ink-soft">
                  <span aria-hidden="true" className="mt-2 size-1.5 shrink-0 rounded-full bg-accent" />
                  {p}
                </li>
              ))}
            </ul>
          </div>
          <SourceNote paths={['README.md', 'FINAL_PROJECT_REPORT.md', 'RELEASE_AUDIT.md']} className="mt-3" />
        </Container>
      </Section>
    </>
  )
}
