/** Shared shell for a view: title, subtitle, and the loading/error/empty states. */

import type { ReactNode } from 'react'

interface PanelProps {
  title: string
  /** ReactNode rather than string, so a subtitle can carry a `Metric` explaining a term
   *  of art in place instead of defining it somewhere else on the page. */
  subtitle?: ReactNode
  children: ReactNode
  actions?: ReactNode
}

export function Panel({ title, subtitle, children, actions }: PanelProps) {
  return (
    <section className="rounded-lg border border-[--color-line] bg-[--color-surface] p-4 sm:p-6">
      <header className="mb-4 flex flex-wrap items-start justify-between gap-2">
        <div>
          <h1 className="text-lg font-semibold">{title}</h1>
          {subtitle ? <p className="mt-1 text-sm text-[--color-ink-muted]">{subtitle}</p> : null}
        </div>
        {actions}
      </header>
      {children}
    </section>
  )
}

/**
 * A metric label with an explanation attached (T5.7).
 *
 * Every number on this dashboard is a term of art — "counterfactual", "slack consumed",
 * "jobs that lost" — and a viva panel will not have read the thesis first. The definition
 * travels with the number rather than living in a legend somewhere else.
 *
 * A native `title` rather than a custom tooltip: it works on keyboard focus, it is read by
 * screen readers, it cannot be clipped by an overflow container, and it needs no
 * positioning logic that could put it off-screen at 1366x768. The dotted underline is what
 * signals it is there at all — a bare `title` is invisible until someone happens to hover.
 */
export function Metric({ label, explain }: { label: string; explain: string }) {
  return (
    <abbr
      title={explain}
      className="cursor-help border-b border-dotted border-[--color-ink-muted] no-underline"
    >
      {label}
    </abbr>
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
 * A refresh failed, but there is still good data on screen (T5.7).
 *
 * **This is what makes `usePolling`'s promise real.** That hook deliberately keeps the
 * last successful response when a later poll fails, so the dashboard can keep showing it —
 * but every view was written as `{data && !error ? ...}`, which threw that data away and
 * blanked the panel on the first failed refresh anyway. The hook kept the data; the views
 * discarded it. A stale number with a warning beside it is far more use during a demo than
 * an empty panel, and the underlying scheduler is unaffected either way.
 *
 * Deliberately a thin strip rather than a box: it sits above content the viewer is still
 * meant to read, so it must not dominate it.
 */
export function StaleNotice({ error, onRetry }: { error: Error; onRetry: () => void }) {
  return (
    <div
      role="status"
      className="mb-4 flex flex-wrap items-center gap-x-3 gap-y-1 rounded-md border border-[--color-moderate] bg-[--color-surface-muted] px-3 py-2 text-sm"
    >
      <span className="font-medium">Showing the last good data</span>
      <span className="text-[--color-ink-muted]">could not refresh — {error.message}</span>
      <button
        type="button"
        onClick={onRetry}
        className="ml-auto rounded-md border border-[--color-line] px-2.5 py-1 text-xs"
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
