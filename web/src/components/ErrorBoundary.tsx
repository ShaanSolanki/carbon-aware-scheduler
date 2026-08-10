/**
 * The last line of defence for a live demo (T5.4).
 *
 * React unmounts the whole tree on an unhandled render error, leaving a blank white page.
 * On a projector, in front of a viva panel, a blank page is indistinguishable from a
 * crashed application — and it undoes a lot of good engineering that nobody can see any
 * more. This catches it and shows something that says what happened and offers a way back.
 */

import { Component, type ErrorInfo, type ReactNode } from 'react'

interface Props {
  children: ReactNode
}

interface State {
  error: Error | null
}

export class ErrorBoundary extends Component<Props, State> {
  override state: State = { error: null }

  static getDerivedStateFromError(error: Error): State {
    return { error }
  }

  override componentDidCatch(error: Error, info: ErrorInfo): void {
    // Kept in the console rather than sent anywhere: this project has no error-reporting
    // backend, and pretending otherwise would be a dead code path.
    console.error('dashboard render error', error, info.componentStack)
  }

  override render(): ReactNode {
    const { error } = this.state
    if (!error) return this.props.children

    return (
      <div className="flex min-h-full items-center justify-center p-8">
        <div className="max-w-lg rounded-lg border border-[--color-line] bg-[--color-surface] p-6">
          <h1 className="text-lg font-semibold">Something in the dashboard broke</h1>
          <p className="mt-2 text-sm text-[--color-ink-muted]">
            The scheduler itself is unaffected — this is the display layer only. Jobs continue to be
            scheduled and deadlines continue to be guarded.
          </p>
          <pre className="mt-4 overflow-x-auto rounded bg-[--color-surface-muted] p-3 text-xs">
            {error.message}
          </pre>
          <button
            type="button"
            onClick={() => this.setState({ error: null })}
            className="mt-4 rounded-md bg-[--color-clean] px-3 py-1.5 text-sm font-medium text-black"
          >
            Try again
          </button>
        </div>
      </div>
    )
  }
}
