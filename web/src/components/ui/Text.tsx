import type { ComponentPropsWithoutRef, ElementType } from 'react'
import { cn } from '@/lib/cn'

export type TextVariant = 'lede' | 'body' | 'small' | 'caption' | 'label'

const variants: Record<TextVariant, string> = {
  lede: 'type-lede',
  body: 'type-body',
  small: 'type-small',
  caption: 'type-caption',
  label: 'type-label',
}

type TextProps<T extends ElementType> = {
  as?: T
  variant?: TextVariant
} & Omit<ComponentPropsWithoutRef<T>, 'as'>

/** Sans-serif text (Geist) in one of the site's text styles. */
export function Text<T extends ElementType = 'p'>({ as, variant = 'body', className, ...props }: TextProps<T>) {
  const Component: ElementType = as ?? 'p'
  return <Component className={cn(variants[variant], className)} {...props} />
}
