/**
 * Runs one prediction per (image, model) pair and guarantees that only the
 * newest request can ever reach the screen.
 *
 * Every change — a new image, a replacement, a removal, a model switch —
 * aborts the request in flight and starts a new sequence number. A response
 * whose sequence is no longer the newest is discarded without touching state,
 * so a slow earlier request can never overwrite a newer result. Unmounting
 * aborts whatever is outstanding.
 *
 * Replace and Remove stay enabled while a request runs: cancelling is the
 * point, not something to prevent.
 */
import { useCallback, useEffect, useRef, useState } from 'react'
import type { PipelineId, PredictionResponse } from '@/lib/predict-api'
import { ApiError, isAbortError, predictImage } from '@/lib/predict-api'
import type { ApiErrorCode } from '@/lib/predict-api'

export type PredictionState =
  | { status: 'idle' }
  | { status: 'loading' }
  | { status: 'success'; data: PredictionResponse }
  | { status: 'error'; code: ApiErrorCode; message: string }

const UNEXPECTED: PredictionState = {
  status: 'error',
  code: 'internal_error',
  message: 'Something went wrong while classifying this image.',
}

export interface UsePredictionResult {
  state: PredictionState
  /** Re-run the current (image, model) pair, for a "Try again" control. */
  retry: () => void
}

export function usePrediction(file: File | null, pipeline: PipelineId): UsePredictionResult {
  const [state, setState] = useState<PredictionState>({ status: 'idle' })
  const [attempt, setAttempt] = useState(0)
  // Monotonic: identifies the newest request. A reply from any older sequence
  // is dropped, which is what prevents stale results.
  const sequenceRef = useRef(0)
  const controllerRef = useRef<AbortController | null>(null)

  useEffect(() => {
    // Whatever was running belongs to a previous (image, model) pair.
    controllerRef.current?.abort()
    const sequence = sequenceRef.current + 1
    sequenceRef.current = sequence

    if (!file) {
      controllerRef.current = null
      // Deriving "idle" during render instead would commit one frame holding
      // the previous image's result after a replace, which is the stale
      // result this hook exists to prevent. Clearing here is deliberate.
      // oxlint-disable-next-line react/set-state-in-effect
      setState({ status: 'idle' })
      return
    }

    const controller = new AbortController()
    controllerRef.current = controller
    setState({ status: 'loading' })

    predictImage(file, pipeline, controller.signal)
      .then((data) => {
        if (sequenceRef.current !== sequence) return // superseded
        setState({ status: 'success', data })
      })
      .catch((error: unknown) => {
        if (sequenceRef.current !== sequence) return // superseded
        // Our own abort: a newer request already owns the screen, and showing
        // an error here would flash a failure the visitor did not cause.
        if (isAbortError(error)) return
        if (error instanceof ApiError) {
          setState({ status: 'error', code: error.code, message: error.message })
          return
        }
        setState(UNEXPECTED)
      })

    return () => {
      controller.abort()
    }
  }, [file, pipeline, attempt])

  const retry = useCallback(() => {
    setAttempt((value) => value + 1)
  }, [])

  return { state, retry }
}
