/** Client-side checks for images chosen in the upload component. */

export const ACCEPTED_IMAGE_TYPES = ['image/jpeg', 'image/png', 'image/webp'] as const
const ACCEPTED_EXTENSIONS = ['.jpg', '.jpeg', '.png', '.webp'] as const

/** Value for <input type="file" accept>. */
export const IMAGE_ACCEPT = [...ACCEPTED_IMAGE_TYPES, ...ACCEPTED_EXTENSIONS].join(',')

/** Upload limit in bytes (10 MB), matching the planned inference API limit. */
export const MAX_IMAGE_BYTES = 10 * 1024 * 1024

export type ImageFileProblem = 'type' | 'size' | 'empty'

/** Returns why a file cannot be used, or null when it looks acceptable. */
export function checkImageFile(file: File): ImageFileProblem | null {
  if (file.size === 0) return 'empty'
  const name = file.name.toLowerCase()
  const typeOk = (ACCEPTED_IMAGE_TYPES as readonly string[]).includes(file.type)
  // Some systems report no MIME type; fall back to the extension then.
  const extensionOk = !file.type && ACCEPTED_EXTENSIONS.some((ext) => name.endsWith(ext))
  if (!typeOk && !extensionOk) return 'type'
  if (file.size > MAX_IMAGE_BYTES) return 'size'
  return null
}

export const PROBLEM_MESSAGES: Record<ImageFileProblem | 'decode', string> = {
  type: 'That file type is not supported. Please choose a JPG, PNG or WebP image.',
  size: 'That image is larger than 10 MB. Please choose a smaller file.',
  empty: 'That file is empty. Please choose another image.',
  decode: 'That file could not be read as an image. Please choose another one.',
}

/** Human-readable file size, e.g. "2.4 MB" or "180 KB". */
export function formatBytes(bytes: number): string {
  if (bytes >= 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(1)} MB`
  return `${Math.max(1, Math.round(bytes / 1024))} KB`
}
