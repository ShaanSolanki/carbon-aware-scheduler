/**
 * Fetch-and-refresh, with the states a dashboard actually needs (T5.5).
 *
 * Replaced by an SSE stream in T5.6 for the views that need to be live. Polling is kept
 * underneath as the fallback, because an EventSource that cannot connect must degrade to a
 * working dashboard rather than a frozen one.
 *
 * **`data` survives a failed refresh.** A poll that fails after a successful one keeps
 * showing the last good values with an error flag beside them, rather than blanking the
 * screen. During a demo, a stale number with a warning is far better than an empty panel —
 * and the underlying scheduler is unaffected by the dashboard losing its connection.
 */

import { useCallback, useEffect, useRef, useState } from 'react'

import { ApiError } from '@/api/client'

export interface PollState<T> {
  data: T | null
  error: Error | null
  /** True only until the first response. Later refreshes do not re-enter loading, or the
   *  whole view would flash a skeleton every interval. */
  loading: boolean
  /** True while a background refresh is in flight, for a subtle indicator. */
  refreshing: boolean
  reload: () => void
}

export function usePolling<T>(
  fetcher: (signal: AbortSignal) => Promise<T>,
  intervalMs = 30_000,
  /**
   * Refetch whenever this value changes — a revision counter from `useRevision` (T5.6).
   *
   * The interval stays as it is rather than being lengthened now that events exist. The
   * stream is best-effort (Redis pub/sub drops messages with no subscriber), so the poll
   * remains the guarantee; events only shorten the typical delay from "up to one interval"
   * to "about immediately".
   */
  refreshOn: number = 0,
): PollState<T> {
  const [data, setData] = useState<T | null>(null)
  const [error, setError] = useState<Error | null>(null)
  const [loading, setLoading] = useState(true)
  const [refreshing, setRefreshing] = useState(false)
  const [tick, setTick] = useState(0)

  // The fetcher is usually an inline arrow, so it is a new function every render. Held in
  // a ref so the effect below depends on the interval and the tick only — otherwise every
  // render would cancel and restart the request, and the view would never settle.
  const fetcherRef = useRef(fetcher)
  fetcherRef.current = fetcher

  useEffect(() => {
    const controller = new AbortController()
    let cancelled = false

    const run = async () => {
      setRefreshing(true)
      try {
        const result = await fetcherRef.current(controller.signal)
        if (cancelled) return
        setData(result)
        setError(null)
      } catch (cause) {
        // An abort is this component unmounting or the interval moving on, not a failure.
        // Reporting it would flash an error every time the user navigates away.
        if (cancelled || (cause instanceof DOMException && cause.name === 'AbortError')) return
        setError(cause instanceof Error ? cause : new ApiError(0, String(cause), 'unknown'))
      } finally {
        if (!cancelled) {
          setLoading(false)
          setRefreshing(false)
        }
      }
    }

    void run()
    const timer = window.setInterval(() => setTick((n) => n + 1), intervalMs)

    return () => {
      cancelled = true
      controller.abort()
      window.clearInterval(timer)
    }
    // `refreshOn` joins the dependency list, so an incoming event re-runs the effect and
    // refetches immediately — and resets the interval, which is what stops a poll firing a
    // fraction of a second after an event-driven fetch has already run.
  }, [intervalMs, tick, refreshOn])

  const reload = useCallback(() => setTick((n) => n + 1), [])

  return { data, error, loading, refreshing, reload }
}
