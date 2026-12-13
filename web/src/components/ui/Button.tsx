import type { ComponentPropsWithoutRef, ReactNode } from 'react'
import { Link, type LinkProps } from 'react-router'
import { cn } from '@/lib/cn'

type ButtonVariant = 'primary' | 'secondary' | 'quiet'
type ButtonSize = 'md' | 'lg'

interface StyleProps {
  variant?: ButtonVariant
  size?: ButtonSize
  /** Icon shown after the label (decorative; hidden from assistive technology). */
  icon?: ReactNode
  className?: string
  children: ReactNode
}

/** Internal route: renders a router <Link>. */
type RouteButtonProps = StyleProps & Omit<LinkProps, 'className' | 'children'> & { href?: never }

/** External or file link: renders an <a>. External links open in a new tab. */
type AnchorButtonProps = StyleProps &
  Omit<ComponentPropsWithoutRef<'a'>, 'className' | 'children'> & {
    href: string
    external?: boolean
    to?: never
  }

/** Action: renders a <button> (type="button" unless stated). */
type ActionButtonProps = StyleProps &
  Omit<ComponentPropsWithoutRef<'button'>, 'className' | 'children'> & { to?: never; href?: never }

export type ButtonProps = RouteButtonProps | AnchorButtonProps | ActionButtonProps

const base =
  'group inline-flex shrink-0 items-center justify-center gap-2 whitespace-nowrap rounded-full font-medium ' +
  'transition-[background-color,color,border-color,transform] duration-300 ease-out-soft ' +
  'active:translate-y-px disabled:pointer-events-none disabled:opacity-50 aria-disabled:pointer-events-none aria-disabled:opacity-50'

const variants: Record<ButtonVariant, string> = {
  primary: 'bg-accent text-on-accent hover:bg-accent-strong',
  secondary: 'border border-line-strong text-ink hover:border-accent hover:text-accent-strong',
  quiet:
    'text-accent underline decoration-accent/40 decoration-1 underline-offset-[6px] hover:text-accent-strong hover:decoration-accent-strong',
}

const sizes: Record<ButtonVariant, Record<ButtonSize, string>> = {
  primary: { md: 'h-11 px-5 text-sm', lg: 'h-12 px-6 text-[0.9375rem]' },
  secondary: { md: 'h-11 px-5 text-sm', lg: 'h-12 px-6 text-[0.9375rem]' },
  // Quiet buttons keep a 44px hit area without visible padding.
  quiet: { md: 'min-h-11 text-sm', lg: 'min-h-12 text-[0.9375rem]' },
}

function Content({ icon, children }: Pick<StyleProps, 'icon' | 'children'>) {
  return (
    <>
      <span>{children}</span>
      {icon ? (
        <span
          aria-hidden="true"
          className="inline-flex transition-transform duration-300 ease-out-soft group-hover:translate-x-0.5"
        >
          {icon}
        </span>
      ) : null}
    </>
  )
}

/** One button style for routes, links and actions. */
export function Button(props: ButtonProps) {
  const { variant = 'primary', size = 'md', icon, className, children } = props
  const classes = cn(base, variants[variant], sizes[variant][size], className)

  if ('to' in props && props.to !== undefined) {
    const { variant: _v, size: _s, icon: _i, className: _c, children: _ch, ...linkProps } = props
    return (
      <Link className={classes} {...linkProps}>
        <Content icon={icon}>{children}</Content>
      </Link>
    )
  }

  if ('href' in props && props.href !== undefined) {
    const { variant: _v, size: _s, icon: _i, className: _c, children: _ch, external, ...anchorProps } =
      props
    const externalProps = external ? { target: '_blank', rel: 'noopener noreferrer' } : {}
    return (
      <a className={classes} {...externalProps} {...anchorProps}>
        <Content icon={icon}>{children}</Content>
        {external ? <span className="sr-only"> (opens in a new tab)</span> : null}
      </a>
    )
  }

  const { variant: _v, size: _s, icon: _i, className: _c, children: _ch, type, ...buttonProps } =
    props as ActionButtonProps
  return (
    <button type={type ?? 'button'} className={classes} {...buttonProps}>
      <Content icon={icon}>{children}</Content>
    </button>
  )
}
