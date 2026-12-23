import { useEffect, useId, useRef, useState } from 'react'
import type { KeyboardEvent } from 'react'
import { CaretDownIcon, WarningCircleIcon } from '@phosphor-icons/react'
import { cn } from '@/lib/cn'
import { STATIC_DEPLOYMENT } from '@/lib/deployment'
import type { PipelineDescriptor, PipelineId } from '@/lib/predict-api'
import { fetchModels, isAbortError } from '@/lib/predict-api'
import { FALLBACK_PIPELINES, PIPELINE_ORDER } from '@/lib/pipelines'

interface Option {
  id: PipelineId
  displayName: string
  description: string
  caution: string | null
  available: boolean
  unavailableReason: string | null
}

const FALLBACK_OPTIONS: Option[] = FALLBACK_PIPELINES.map((p) => ({
  id: p.id,
  displayName: p.display_name,
  description: p.description,
  caution: p.pre_selection_caution,
  available: true,
  unavailableReason: null,
}))

function toOption(descriptor: PipelineDescriptor): Option {
  return {
    id: descriptor.id,
    displayName: descriptor.display_name,
    description: descriptor.description,
    caution: descriptor.pre_selection_caution,
    available: descriptor.state.warmed !== null,
    unavailableReason: descriptor.state.load_error,
  }
}

/**
 * Model metadata from /api/models, with the static list as an immediate
 * fallback so the selector renders before the request answers. The live
 * response is the source of truth for the caution text and for which models
 * the server can actually serve.
 */
function useModelOptions(): Option[] {
  const [options, setOptions] = useState<Option[]>(FALLBACK_OPTIONS)

  useEffect(() => {
    // The public static build has no API: keep the static list, request nothing.
    if (STATIC_DEPLOYMENT) return
    const controller = new AbortController()
    fetchModels(controller.signal)
      .then((response) => {
        const byId = new Map(response.pipelines.map((p) => [p.id, toOption(p)]))
        // Keep the documented order even if the response order ever changes.
        const ordered = PIPELINE_ORDER.map((id) => byId.get(id)).filter(
          (option): option is Option => option !== undefined,
        )
        if (ordered.length > 0) setOptions(ordered)
      })
      .catch((error: unknown) => {
        // The selector still works from the fallback; a failed /api/models is
        // reported by the prediction itself, not by a second error banner.
        if (!isAbortError(error)) setOptions(FALLBACK_OPTIONS)
      })
    return () => {
      controller.abort()
    }
  }, [])

  return options
}

interface ModelSelectorProps {
  value: PipelineId
  onChange: (pipeline: PipelineId) => void
  className?: string
}

const pill =
  'inline-flex items-center gap-1.5 rounded-full px-3 py-1.5 text-[0.8125rem] font-medium ' +
  'transition-[background-color,color] duration-200 ease-out-soft'

/**
 * Compact model picker for the hero: the active model, with the two earlier
 * models kept behind a "Test previous models" disclosure. Specialist6 is the
 * default and is listed first.
 *
 * The Augmented CNN's caution is rendered on its option, before it can be
 * chosen, because that model names every image including photographs with no
 * flower in them.
 */
export function ModelSelector({ value, onChange, className }: ModelSelectorProps) {
  const options = useModelOptions()
  const [expanded, setExpanded] = useState(false)
  const groupId = useId()
  const buttonsRef = useRef<Array<HTMLButtonElement | null>>([])

  const active = options.find((option) => option.id === value)
  const selectedIndex = options.findIndex((option) => option.id === value)

  function select(index: number) {
    const option = options[index]
    if (!option || !option.available) return
    onChange(option.id)
    buttonsRef.current[index]?.focus()
  }

  function move(from: number, delta: number) {
    const total = options.length
    for (let step = 1; step <= total; step += 1) {
      const index = (from + delta * step + total * total) % total
      if (options[index]?.available) {
        select(index)
        return
      }
    }
  }

  function onKeyDown(event: KeyboardEvent<HTMLButtonElement>, index: number) {
    switch (event.key) {
      case 'ArrowDown':
      case 'ArrowRight':
        event.preventDefault()
        move(index, 1)
        break
      case 'ArrowUp':
      case 'ArrowLeft':
        event.preventDefault()
        move(index, -1)
        break
      case 'Home':
        event.preventDefault()
        move(-1, 1)
        break
      case 'End':
        event.preventDefault()
        move(options.length, -1)
        break
      default:
        break
    }
  }

  return (
    <div className={cn('w-full max-w-xl text-left', className)}>
      <div className="flex flex-wrap items-center justify-center gap-x-3 gap-y-1.5">
        {!expanded ? (
          <p className="type-small text-ink-soft">
            Model: <span className="font-medium text-ink">{active?.displayName ?? '—'}</span>
          </p>
        ) : null}
        <button
          type="button"
          aria-expanded={expanded}
          aria-controls={groupId}
          onClick={() => setExpanded((open) => !open)}
          className={cn(
            pill,
            'glass-pill text-ink-soft hover:text-ink',
            expanded && 'glass-pill-raised text-ink',
          )}
        >
          {expanded ? 'Hide previous models' : 'Test previous models'}
          <CaretDownIcon
            aria-hidden="true"
            className={cn('size-3.5 transition-transform duration-300 ease-out-soft', expanded && 'rotate-180')}
          />
        </button>
      </div>

      <div
        id={groupId}
        role="radiogroup"
        aria-label="Classification model"
        hidden={!expanded}
        className="glass-panel mt-3 grid gap-1 rounded-surface p-2"
      >
        {options.map((option, index) => {
          const checked = option.id === value
          const descriptionId = `${groupId}-${option.id}-description`
          return (
            <div key={option.id}>
              <button
                ref={(node) => {
                  buttonsRef.current[index] = node
                }}
                type="button"
                role="radio"
                aria-checked={checked}
                aria-describedby={descriptionId}
                disabled={!option.available}
                tabIndex={checked || (selectedIndex === -1 && index === 0) ? 0 : -1}
                onClick={() => select(index)}
                onKeyDown={(event) => onKeyDown(event, index)}
                className={cn(
                  'flex w-full items-start gap-2.5 rounded-xl px-3 py-2.5 text-left',
                  'transition-[background-color] duration-200 ease-out-soft',
                  'disabled:cursor-not-allowed disabled:opacity-55',
                  checked ? 'bg-accent-soft/80' : 'hover:bg-accent-soft/45',
                )}
              >
                <span
                  aria-hidden="true"
                  className={cn(
                    'mt-1 flex size-4 shrink-0 items-center justify-center rounded-full border',
                    checked ? 'border-accent-strong' : 'border-line-strong',
                  )}
                >
                  {checked ? <span className="size-2 rounded-full bg-accent-strong" /> : null}
                </span>
                <span className="min-w-0">
                  <span className="block text-sm font-medium text-ink">{option.displayName}</span>
                  <span id={descriptionId} className="type-caption mt-0.5 block text-ink-soft">
                    {option.description}
                    {option.caution ? (
                      <span className="mt-1 flex items-start gap-1.5 text-caution">
                        <WarningCircleIcon aria-hidden="true" className="mt-px size-3.5 shrink-0" />
                        {option.caution}
                      </span>
                    ) : null}
                    {!option.available ? (
                      <span className="mt-1 block text-caution">
                        Unavailable: {option.unavailableReason ?? 'the server could not load this model.'}
                      </span>
                    ) : null}
                  </span>
                </span>
              </button>
            </div>
          )
        })}
      </div>
    </div>
  )
}
