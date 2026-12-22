/**
 * Typed client for the local inference API (api/app.py).
 *
 * The API binds 127.0.0.1 and sends no CORS headers, so requests must be
 * same-origin: in development that is the `/api` proxy in vite.config.ts.
 * Set VITE_API_BASE_URL only if the API is served from somewhere else.
 *
 * Every field below mirrors a field the API actually returns. Nothing is
 * derived, renamed or recomputed here: the prose in `outcome_explanation`
 * and `disclosures` is written by the backend and is rendered verbatim.
 */

const BASE = (import.meta.env.VITE_API_BASE_URL as string | undefined) ?? ''

export type PipelineId = 'specialist6' | 'stage3_mobilenet' | 'augmented_cnn'
export type Outcome = 'species' | 'unknown_flower' | 'non_flower'
export type StepName = 'flower_gate' | 'p_other' | 'entropy' | 'argmax'

/**
 * One entry in the decision chain.
 *
 * `rejected` is true if and only if this step rejected the image. It never
 * means "this check ran": steps that did not run are absent from the array.
 * At most one step is `rejected`, it is always last, and the outcome then
 * equals its `rejects_as` (enforced server-side in api/pipelines/base.py).
 */
export interface DecisionStep {
  step: StepName
  score_name: string | null
  score: number | null
  threshold: number | null
  comparison: string | null
  rejected: boolean
  rejects_as: Outcome | null
}

export interface ClassScore {
  name: string
  score: number
}

export interface PredictionResponse {
  request_id: string
  pipeline: PipelineId
  display_name: string
  rejection_capable: boolean
  outcome: Outcome
  outcome_explanation: string
  species: string | null
  /** Empty only when a gate rejection meant the classifier never ran. */
  class_scores: ClassScore[]
  decision_path: DecisionStep[]
  /** Keys differ per pipeline on purpose, so scores are never compared. */
  thresholds: Record<string, number | string>
  provenance: Record<string, unknown>
  disclosures: string[]
  timing_ms: { preprocess: number; inference: number }
}

export interface PipelineState {
  integrity_verified: boolean
  loaded: boolean
  warmed: Record<string, number[]> | null
  load_error: string | null
}

export interface PipelineDescriptor {
  id: PipelineId
  display_name: string
  description: string
  rejection_capable: boolean
  /** Shown beside the option before it can be chosen (Augmented CNN only). */
  pre_selection_caution: string | null
  thresholds: Record<string, number | string>
  disclosures: string[]
  state: PipelineState
}

export interface ModelsResponse {
  default_pipeline: PipelineId
  pipelines: PipelineDescriptor[]
}

export type ApiErrorCode =
  | 'image_missing'
  | 'image_unreadable'
  | 'unsupported_type'
  | 'image_too_large'
  | 'image_dimensions_too_large'
  | 'unknown_pipeline'
  | 'method_not_allowed'
  | 'pipeline_unavailable'
  | 'internal_error'
  /** Client-side only: the request never reached the API. */
  | 'network_error'

const FALLBACK_MESSAGE =
  'The classifier did not respond. Check that the local API is running, then try again.'

export class ApiError extends Error {
  readonly code: ApiErrorCode

  constructor(code: ApiErrorCode, message: string) {
    super(message)
    this.name = 'ApiError'
    this.code = code
  }
}

export function isAbortError(error: unknown): boolean {
  return error instanceof Error && error.name === 'AbortError'
}

/** Turn a non-2xx response into an ApiError, surfacing the server's message. */
async function toApiError(response: Response): Promise<ApiError> {
  let code: ApiErrorCode = 'internal_error'
  let message = FALLBACK_MESSAGE
  try {
    const body: unknown = await response.json()
    const error = (body as { error?: { code?: string; message?: string } } | null)?.error
    if (typeof error?.code === 'string') code = error.code as ApiErrorCode
    if (typeof error?.message === 'string' && error.message) message = error.message
  } catch {
    // Not JSON: a dev-proxy failure or an HTML error page. Keep the fallback.
  }
  return new ApiError(code, message)
}

/**
 * Classify one image with one pipeline.
 *
 * `pipeline` goes in the form body because api/app.py reads it from
 * request.form; a query string would be ignored and the default used.
 */
export async function predictImage(
  file: File,
  pipeline: PipelineId,
  signal: AbortSignal,
): Promise<PredictionResponse> {
  const body = new FormData()
  body.append('image', file, file.name)
  body.append('pipeline', pipeline)

  let response: Response
  try {
    response = await fetch(`${BASE}/api/predict`, { method: 'POST', body, signal })
  } catch (error) {
    if (isAbortError(error)) throw error
    throw new ApiError('network_error', FALLBACK_MESSAGE)
  }
  if (!response.ok) throw await toApiError(response)
  return (await response.json()) as PredictionResponse
}

/** Model metadata for the selector. Loads no model and runs no inference. */
export async function fetchModels(signal: AbortSignal): Promise<ModelsResponse> {
  let response: Response
  try {
    response = await fetch(`${BASE}/api/models`, { signal })
  } catch (error) {
    if (isAbortError(error)) throw error
    throw new ApiError('network_error', FALLBACK_MESSAGE)
  }
  if (!response.ok) throw await toApiError(response)
  return (await response.json()) as ModelsResponse
}
