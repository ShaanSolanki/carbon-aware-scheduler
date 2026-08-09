/** Shared shell for a view: title, subtitle, and the loading/error/empty states. */

import type { ReactNode } from 'react'

interface PanelProps {
  title: string
  subtitle?: string
  children: ReactNode
  actions?: ReactNode
}

export function Panel({ title, subtitle, children, actions }: PanelProps) {
  return (
    <section className="rounded-lg border border-[--color-line] bg-[--color-surface] p-4 sm:p-6">
      <header className="mb-4 flex flex-wrap items-start justify-between gap-2">
        <div>
          <h1 className="text-lg font-semibold">{title}</h1>
          {subtitle ? (
            <p className="mt-1 text-sm text-[--color-ink-muted]">{subtitle}</p>
          ) : null}
        </div>
        {actions}
      </header>
      {children}
    </section>
  )
}

/** A skeleton, not a spinner. A spinner says "something is happening"; a skeleton says
 *  "content of roughly this shape is coming", which stops the layout jumping when it
 *  arrives. */
export function Skeleton({ height = 200 }: { height?: number }) {
  return (
    <div
      className="animate-pulse rounded-md bg-[--color-surface-muted]"
      style={{ height }}
      aria-hidden
    />
  )
}

/**
 * An error the viewer can act on.
 *
 * States plainly that the scheduler is unaffected, because it is: this dashboard is a
 * read-only view, and a failed GET says nothing about whether jobs are being scheduled or
 * deadlines guarded. Without that sentence a panel of red text on a projector reads as
 * "the system is down".
 */
export function ErrorState({ error, onRetry }: { error: Error; onRetry: () => void }) {
  return (
    <div className="rounded-md border border-[--color-dirty] bg-[--color-surface-muted] p-4">
      <p className="font-medium">Could not load this view</p>
      <p className="mt-1 text-sm text-[--color-ink-muted]">{error.message}</p>
      <p className="mt-1 text-sm text-[--color-ink-muted]">
        The scheduler is unaffected — this is the display layer only.
      </p>
      <button
        type="button"
        onClick={onRetry}
        className="mt-3 rounded-md border border-[--color-line] px-3 py-1.5 text-sm"
      >
        Retry
      </button>
    </div>
  )
}

/**
 * Nothing to show, said in a way that distinguishes "empty" from "broken".
 *
 * "No deferred jobs" is a healthy, common state. Rendering an empty chart instead would
 * look like zero carbon, which is a very different claim.
 */
export function EmptyState({ message, hint }: { message: string; hint?: string }) {
  return (
    <div className="rounded-md border border-dashed border-[--color-line] p-8 text-center">
      <p className="text-sm font-medium">{message}</p>
      {hint ? <p className="mt-1 text-sm text-[--color-ink-muted]">{hint}</p> : null}
    </div>
  )
}
