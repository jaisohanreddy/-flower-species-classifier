import { ArrowClockwiseIcon } from '@phosphor-icons/react'
import { GATE } from '@/content/research'
import { cn } from '@/lib/cn'
import { LIVE_PREDICTION_SENTENCE, outcomeHeading, outcomeLabel } from '@/lib/pipelines'
import type { ClassScore, DecisionStep, PredictionResponse } from '@/lib/predict-api'
import type { PredictionState } from '@/hooks/usePrediction'
import { Notice } from '@/components/content/Notice'
import { SourceNote } from '@/components/content/SourceNote'
import { Button } from '@/components/ui/Button'
import { Heading } from '@/components/ui/Heading'
import { Text } from '@/components/ui/Text'

/** Class scores are probabilities; show them as percentages. */
function percent(value: number): string {
  if (value > 0 && value < 0.0001) return '<0.01%'
  return `${(value * 100).toFixed(2)}%`
}

/**
 * Decision-path scores are shown raw, never as percentages: entropy is in
 * nats, not a probability, so a percentage would be meaningless.
 */
function raw(value: number): string {
  return value.toFixed(4)
}

function ScoreBars({ scores, highlight }: { scores: ClassScore[]; highlight: string | null }) {
  return (
    <ul className="grid gap-3">
      {scores.map((entry) => {
        const strong = entry.name === highlight
        return (
          <li
            key={entry.name}
            className="grid gap-1.5 sm:grid-cols-[minmax(0,8rem)_minmax(0,1fr)_5rem] sm:items-center sm:gap-4"
          >
            <p className={cn('type-small text-ink', strong && 'font-semibold')}>{entry.name}</p>
            <div
              className="h-3 rounded-full bg-mist"
              title={`${entry.name}: ${percent(entry.score)}`}
            >
              <div
                aria-hidden="true"
                className={cn('h-full rounded-full', strong ? 'bg-chart-1' : 'bg-chart-1/45')}
                style={{ width: `${Math.max(entry.score * 100, 0.5)}%` }}
              />
            </div>
            <p
              className={cn(
                'type-small tabular text-ink sm:text-right',
                strong ? 'font-semibold' : 'font-medium',
              )}
            >
              {percent(entry.score)}
            </p>
          </li>
        )
      })}
    </ul>
  )
}

function DecisionPath({ steps }: { steps: DecisionStep[] }) {
  return (
    <ol className="grid gap-2">
      {steps.map((step) => (
        <li
          key={step.step}
          className="flex flex-wrap items-baseline gap-x-3 gap-y-1 border-t border-line pt-2"
        >
          <span className="type-small font-medium text-ink">{step.step}</span>
          {step.score !== null && step.threshold !== null ? (
            <span className="type-caption tabular text-ink-soft">
              {step.score_name} {raw(step.score)} · threshold {raw(step.threshold)}
            </span>
          ) : (
            <span className="type-caption text-ink-soft">{step.comparison}</span>
          )}
          <span
            className={cn(
              'type-caption ml-auto font-medium',
              step.rejected ? 'text-caution' : 'text-ink-muted',
            )}
          >
            {step.rejected ? 'rejected here' : 'passed'}
          </span>
        </li>
      ))}
    </ol>
  )
}

/**
 * Shown only on a gate rejection. The gate is a model with a measured
 * false-rejection rate, so a rejection is not proof that the photograph holds
 * no flower. The figure and its evaluation context come from the frozen gate
 * report; nothing here is computed from the visitor's image.
 */
function GateMissNote() {
  return (
    <div className="max-w-[68ch] rounded-surface border border-line bg-paper-raised/70 p-4">
      <Text variant="small" className="text-ink-soft">
        Genuine flowers are sometimes missed. On the gate&rsquo;s frozen test set of flower
        photographs, {GATE.testFrr} were rejected this way. That is a fixed test set measured once,
        not a statement about this image, so a photograph that does contain a flower can still land
        here.
      </Text>
      <SourceNote paths={['gate_report.json', 'gate_threshold.json']} className="mt-2" />
    </div>
  )
}

function Result({ data }: { data: PredictionResponse }) {
  const { outcome, pipeline, species, class_scores: scores, disclosures } = data
  // The panel already carries this sentence as the limitations heading.
  const limitations = disclosures.filter((line) => line !== LIVE_PREDICTION_SENTENCE)

  return (
    <div className="grid gap-8">
      <div className="grid gap-3">
        <Text variant="caption" className="font-medium tracking-wide text-ink-muted uppercase">
          {outcomeLabel(outcome)}
        </Text>
        <Heading as="h3" size="md">
          {outcomeHeading(pipeline, outcome, species)}
        </Heading>
        <Text className="max-w-[68ch] text-ink-soft">{data.outcome_explanation}</Text>
        {outcome === 'non_flower' ? <GateMissNote /> : null}
        <Text variant="small" className="text-ink-muted">
          Model: <span className="font-medium text-ink">{data.display_name}</span> ·{' '}
          {data.timing_ms.preprocess + data.timing_ms.inference} ms
        </Text>
      </div>

      <div className="grid gap-8 lg:grid-cols-2">
        <section aria-labelledby={`${data.request_id}-scores`} className="grid gap-4">
          <Heading as="h4" id={`${data.request_id}-scores`} size="sm">
            Class scores
          </Heading>
          {scores.length > 0 ? (
            <>
              <ScoreBars scores={scores} highlight={outcome === 'species' ? species : null} />
              <Text variant="caption" className="text-ink-muted">
                Raw softmax outputs, not calibrated probabilities.
              </Text>
            </>
          ) : (
            <Text variant="small" className="max-w-[56ch] text-ink-soft">
              None: the flower gate rejected this image, so the classifier never ran.
            </Text>
          )}
        </section>

        <section aria-labelledby={`${data.request_id}-path`} className="grid gap-4">
          <Heading as="h4" id={`${data.request_id}-path`} size="sm">
            Decision path
          </Heading>
          <DecisionPath steps={data.decision_path} />
          <Text variant="caption" className="text-ink-muted">
            Thresholds are read from the project&rsquo;s frozen calibration files.
          </Text>
        </section>
      </div>

      <Notice tone="caution" title={LIVE_PREDICTION_SENTENCE}>
        <ul className="grid gap-2 pl-4 list-disc marker:text-caution">
          {limitations.map((line) => (
            <li key={line}>{line}</li>
          ))}
        </ul>
      </Notice>
    </div>
  )
}

function Skeleton() {
  return (
    <div aria-hidden="true" className="grid gap-6">
      <div className="h-4 w-40 rounded-full bg-mist" />
      <div className="h-9 w-72 max-w-full rounded-full bg-mist" />
      <div className="grid gap-3">
        {[0, 1, 2, 3, 4].map((row) => (
          <div key={row} className="h-3 rounded-full bg-mist" />
        ))}
      </div>
    </div>
  )
}

interface PredictionPanelProps {
  state: PredictionState
  onRetry: () => void
}

/**
 * Renders the live prediction below the hero. Every claim shown here comes
 * from the API response; the panel adds no research figures of its own, and
 * the frozen evaluation results stay on the Research and Models pages.
 */
export function PredictionPanel({ state, onRetry }: PredictionPanelProps) {
  if (state.status === 'idle') return null

  return (
    <div aria-busy={state.status === 'loading'}>
      <div role="status" aria-live="polite" className="sr-only">
        {state.status === 'loading' ? 'Classifying your image.' : null}
        {state.status === 'success'
          ? `${outcomeHeading(state.data.pipeline, state.data.outcome, state.data.species)}, from ${state.data.display_name}.`
          : null}
        {state.status === 'error' ? state.message : null}
      </div>

      {state.status === 'loading' ? <Skeleton /> : null}
      {state.status === 'success' ? <Result data={state.data} /> : null}
      {state.status === 'error' ? (
        <div className="grid gap-4">
          <Notice tone="caution" title="This image could not be classified">
            {state.message}
          </Notice>
          <div>
            <Button variant="secondary" onClick={onRetry} icon={<ArrowClockwiseIcon className="size-4" />}>
              Try again
            </Button>
          </div>
        </div>
      ) : null}
    </div>
  )
}
