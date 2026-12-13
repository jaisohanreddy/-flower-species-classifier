import type { ComponentPropsWithoutRef, ElementType } from 'react'
import { cn } from '@/lib/cn'

type ContainerWidth = 'prose' | 'content' | 'wide'

const widths: Record<ContainerWidth, string> = {
  prose: 'max-w-3xl',
  content: 'max-w-6xl',
  wide: 'max-w-[1400px]',
}

type ContainerProps<T extends ElementType> = {
  as?: T
  width?: ContainerWidth
} & Omit<ComponentPropsWithoutRef<T>, 'as'>

/** Horizontally centred column with the site's side gutters. */
export function Container<T extends ElementType = 'div'>({
  as,
  width = 'content',
  className,
  ...props
}: ContainerProps<T>) {
  const Component: ElementType = as ?? 'div'
  return (
    <Component
      className={cn('mx-auto w-full px-4 sm:px-6 lg:px-10', widths[width], className)}
      {...props}
    />
  )
}
