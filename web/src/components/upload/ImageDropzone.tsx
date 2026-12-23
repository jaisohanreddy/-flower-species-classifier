import { useEffect, useId, useRef, useState } from 'react'
import type { ChangeEvent, DragEvent } from 'react'
import { ArrowsClockwiseIcon, TrashIcon, UploadSimpleIcon, WarningCircleIcon } from '@phosphor-icons/react'
import { cn } from '@/lib/cn'
import { STATIC_DEPLOYMENT } from '@/lib/deployment'
import { checkImageFile, formatBytes, IMAGE_ACCEPT, PROBLEM_MESSAGES } from '@/lib/image-file'

interface SelectedImage {
  file: File
  /** Object URL for the local preview; revoked when replaced or removed. */
  url: string
  /**
   * 'decoding' until the browser has decoded the preview, 'ready' afterwards.
   * The file is only reported to the page once it reaches 'ready', so an
   * image the browser cannot decode never starts a prediction.
   */
  status: 'decoding' | 'ready'
  width?: number
  height?: number
}

interface ImageDropzoneProps {
  /** Called with the chosen file, or null when it is removed. */
  onFileChange?: (file: File | null) => void
  /**
   * True while a prediction is running. It only changes the caption: Replace
   * and Remove stay enabled, because cancelling a running prediction is the
   * point, not something to prevent.
   */
  busy?: boolean
  className?: string
}

const smallPill =
  'inline-flex h-8 items-center gap-1.5 rounded-full px-3 text-[0.8125rem] font-medium sm:h-9 sm:px-3.5 ' +
  'transition-[background-color,color,border-color] duration-200 ease-out-soft active:translate-y-px'

/**
 * Image picker for the home hero: drag and drop, click or keyboard to browse,
 * then a local preview with Replace and Remove. This component only reports
 * the chosen file; the request to the local inference API is made by the page.
 *
 * A file is reported only after three things hold: its type and size pass,
 * and the browser has decoded it into the preview. A file that fails to
 * decode is refused here and never reaches the page, so no prediction is
 * started for it.
 *
 * The panel keeps one fixed height in every state, so choosing or removing a
 * file never shifts the surrounding layout.
 */
export function ImageDropzone({ onFileChange, busy = false, className }: ImageDropzoneProps) {
  const inputRef = useRef<HTMLInputElement>(null)
  const dragDepth = useRef(0)
  const inputId = useId()
  const hintId = useId()
  const [image, setImage] = useState<SelectedImage | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [dragging, setDragging] = useState(false)
  const [announcement, setAnnouncement] = useState('')
  // The preview currently being decoded. A load or error event whose URL is no
  // longer this one belongs to a superseded selection and is ignored.
  const activeUrlRef = useRef<string | null>(null)

  // Release the preview's memory when the image is replaced or removed.
  const imageUrl = image?.url
  useEffect(() => {
    if (!imageUrl) return
    return () => URL.revokeObjectURL(imageUrl)
  }, [imageUrl])

  // A file dropped just outside the panel would otherwise make the browser
  // navigate away to open it.
  useEffect(() => {
    const block = (event: globalThis.DragEvent) => {
      if (event.dataTransfer?.types.includes('Files')) event.preventDefault()
    }
    window.addEventListener('dragover', block)
    window.addEventListener('drop', block)
    return () => {
      window.removeEventListener('dragover', block)
      window.removeEventListener('drop', block)
    }
  }, [])

  function choose(file: File | undefined) {
    if (!file) return
    const problem = checkImageFile(file)
    if (problem) {
      // Keep any image already shown; just explain why this one was refused.
      setError(PROBLEM_MESSAGES[problem])
      setAnnouncement(PROBLEM_MESSAGES[problem])
      return
    }
    setError(null)
    const url = URL.createObjectURL(file)
    activeUrlRef.current = url
    // Reported to the page only once the preview decodes; see onPreviewLoad.
    setImage({ file, url, status: 'decoding' })
    setAnnouncement(
      STATIC_DEPLOYMENT
        ? `Selected ${file.name}. Preview only: it will not be classified on this public website.`
        : `Selected ${file.name}.`,
    )
  }

  function onInputChange(event: ChangeEvent<HTMLInputElement>) {
    choose(event.target.files?.[0])
    // Allow choosing the same file again after removing it.
    event.target.value = ''
  }

  function remove() {
    activeUrlRef.current = null
    setImage(null)
    setError(null)
    setAnnouncement('Image removed.')
    onFileChange?.(null)
    requestAnimationFrame(() => inputRef.current?.focus())
  }

  /** The preview decoded: the file is real, so the page may classify it. */
  function onPreviewLoad(selected: SelectedImage, element: HTMLImageElement) {
    // A load from a preview that has already been replaced must not start a
    // prediction for an image the visitor is no longer looking at.
    if (selected.url !== activeUrlRef.current || selected.status === 'ready') return
    const { naturalWidth: width, naturalHeight: height } = element
    setImage((current) =>
      current?.url === selected.url ? { ...current, status: 'ready', width, height } : current,
    )
    onFileChange?.(selected.file)
  }

  /** The browser could not decode the file: refuse it without any request. */
  function onPreviewError(selected: SelectedImage) {
    // An error from a superseded preview must not discard the newer image.
    if (selected.url !== activeUrlRef.current) return
    activeUrlRef.current = null
    setImage(null)
    setError(PROBLEM_MESSAGES.decode)
    setAnnouncement(PROBLEM_MESSAGES.decode)
    // Clears any result still shown for a previously accepted image. When no
    // file had been reported this is a no-op: the page's state is already null.
    onFileChange?.(null)
  }

  const hasFiles = (event: DragEvent) => event.dataTransfer.types.includes('Files')
  const dragHandlers = {
    onDragEnter(event: DragEvent) {
      if (!hasFiles(event)) return
      event.preventDefault()
      dragDepth.current += 1
      setDragging(true)
    },
    onDragOver(event: DragEvent) {
      if (!hasFiles(event)) return
      event.preventDefault()
      event.dataTransfer.dropEffect = 'copy'
    },
    onDragLeave(event: DragEvent) {
      if (!hasFiles(event)) return
      dragDepth.current = Math.max(0, dragDepth.current - 1)
      if (dragDepth.current === 0) setDragging(false)
    },
    onDrop(event: DragEvent) {
      if (!hasFiles(event)) return
      event.preventDefault()
      dragDepth.current = 0
      setDragging(false)
      choose(event.dataTransfer.files[0])
    },
  }

  return (
    <div
      {...dragHandlers}
      data-dragging={dragging}
      className={cn('relative h-52 w-full max-w-xl text-left [@media(max-height:760px)]:h-44', className)}
    >
      {/* Always mounted, so focus and the Replace button can reach it in every state. */}
      <input
        ref={inputRef}
        id={inputId}
        type="file"
        accept={IMAGE_ACCEPT}
        aria-describedby={hintId}
        onChange={onInputChange}
        className="peer sr-only"
        {...(image ? { tabIndex: -1, 'aria-hidden': true } : { 'aria-label': 'Choose a flower image' })}
      />

      {image ? (
        <div
          className={cn(
            'glass-panel flex size-full items-center gap-4 rounded-surface p-3 sm:gap-5 sm:p-4',
            dragging && 'ring-2 ring-accent',
          )}
        >
          <div className="relative size-20 shrink-0 overflow-hidden rounded-xl bg-mist sm:size-auto sm:h-full sm:aspect-square">
            {/* Keyed by the object URL, so replacing the image mounts a fresh
                element. The previous one is detached with its in-flight decode,
                and its events can no longer reach a handler. */}
            <img
              key={image.url}
              src={image.url}
              alt={`Preview of ${image.file.name}`}
              className="size-full object-cover"
              onLoad={(event) => onPreviewLoad(image, event.currentTarget)}
              onError={() => onPreviewError(image)}
            />
          </div>

          <div className="flex min-w-0 flex-1 flex-col justify-center">
            <p className="type-caption hidden text-ink-soft sm:block">Selected image</p>
            <p className="truncate font-medium text-ink sm:mt-1" title={image.file.name}>
              {image.file.name}
            </p>
            <p className="type-small mt-0.5 text-ink-soft">
              {formatBytes(image.file.size)}
              {image.width && image.height ? ` · ${image.width} × ${image.height} px` : ''}
            </p>
            {error ? (
              <p id={hintId} className="type-caption mt-2 flex items-start gap-1.5 text-caution">
                <WarningCircleIcon aria-hidden="true" className="mt-px size-3.5 shrink-0" />
                {error}
              </p>
            ) : (
              <p id={hintId} className="type-caption mt-2 text-ink-soft">
                {image.status === 'decoding'
                  ? 'Checking the image\u2026'
                  : busy
                    ? 'Classifying\u2026'
                    : STATIC_DEPLOYMENT
                      ? 'Preview only: not classified on this public website.'
                      : 'Classified by the model running on this computer.'}
              </p>
            )}
            <div className="mt-2.5 flex flex-nowrap gap-1.5 sm:mt-3 sm:gap-2">
              <button
                type="button"
                onClick={() => inputRef.current?.click()}
                className={cn(smallPill, 'glass-pill-raised text-ink hover:text-accent-strong')}
              >
                <ArrowsClockwiseIcon aria-hidden="true" className="size-3.5" />
                Replace
              </button>
              <button
                type="button"
                onClick={remove}
                className={cn(smallPill, 'glass-pill text-ink-soft hover:text-ink')}
              >
                <TrashIcon aria-hidden="true" className="size-3.5" />
                Remove
              </button>
            </div>
          </div>

          {dragging ? (
            <div className="pointer-events-none absolute inset-0 flex items-center justify-center rounded-surface bg-paper/80 font-medium text-ink">
              Drop to replace the image
            </div>
          ) : null}
        </div>
      ) : (
        <label
          htmlFor={inputId}
          className={cn(
            'glass-panel group relative flex size-full cursor-pointer flex-col items-center justify-center gap-2.5 rounded-surface px-5 text-center',
            'transition-[background-color,box-shadow] duration-300 ease-out-soft',
            'peer-focus-visible:outline-2 peer-focus-visible:outline-offset-3 peer-focus-visible:outline-accent',
            dragging && 'bg-accent-soft/70',
          )}
        >
          {/* Inner dashed edge: the conventional drop-target cue. */}
          <span
            aria-hidden="true"
            className={cn(
              'pointer-events-none absolute inset-2 rounded-xl border border-dashed transition-colors duration-300',
              dragging ? 'border-accent' : 'border-accent/35 group-hover:border-accent/70',
            )}
          />
          <span
            aria-hidden="true"
            className={cn(
              'glass-pill-raised flex size-11 items-center justify-center rounded-full text-accent transition-transform duration-300 ease-out-soft',
              dragging ? '-translate-y-0.5 scale-105' : 'group-hover:-translate-y-0.5',
            )}
          >
            <UploadSimpleIcon className="size-5" />
          </span>
          <span className="font-medium text-ink">
            {dragging ? 'Release to add your image' : 'Drop your flower image here'}
          </span>
          <span className="type-small flex items-center gap-2 text-ink-soft">
            or
            <span className="glass-pill-raised inline-flex h-8 items-center rounded-full px-3.5 text-[0.8125rem] font-medium text-ink group-hover:text-accent-strong">
              Browse files
            </span>
          </span>
          {error ? (
            <span id={hintId} className="type-caption flex items-center gap-1.5 text-caution">
              <WarningCircleIcon aria-hidden="true" className="size-3.5 shrink-0" />
              {error}
            </span>
          ) : (
            <span id={hintId} className="type-caption text-ink-soft">
              JPG, PNG or WebP, up to 10 MB
            </span>
          )}
        </label>
      )}

      {/* Announces selections and problems to screen readers. */}
      <p role="status" aria-live="polite" className="sr-only">
        {announcement}
      </p>
    </div>
  )
}
