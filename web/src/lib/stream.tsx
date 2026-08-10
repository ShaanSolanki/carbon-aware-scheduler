/**
 * One SSE connection for the whole dashboard (T5.6).
 *
 * A provider rather than `useStream` in each view, because five views would open five
 * EventSources to the same origin — and browsers cap concurrent HTTP/1.1 connections per
 * origin at six. Five long-lived streams would leave one connection for every API call the
 * dashboard makes, which manifests as requests that hang until a stream happens to close.
 *
 * Views do not receive events. They receive a **revision number per event type**, and
 * refetch when the one they care about changes. That keeps the "events are a nudge, the
 * poll is the truth" rule from `useStream` structural rather than a convention each view
 * has to remember: there is no event payload available to render from, so no view can
 * accidentally start rendering from it.
 */

import { createContext, useCallback, useContext, useMemo, useState, type ReactNode } from 'react'

import { useStream, type StreamEvent, type StreamEventType, type StreamStatus } from './useStream'

type Revisions = Record<StreamEventType, number>

const ZERO: Revisions = { job_state: 0, plan: 0, intensity: 0 }

interface StreamValue {
  status: StreamStatus
  revisions: Revisions
}

const StreamContext = createContext<StreamValue>({
  status: 'connecting',
  revisions: ZERO,
})

export function StreamProvider({ children }: { children: ReactNode }) {
  const [revisions, setRevisions] = useState<Revisions>(ZERO)

  const onEvent = useCallback((event: StreamEvent) => {
    setRevisions((current) =>
      // An unrecognised type from a newer backend is ignored rather than added: the
      // consumers below index this object by a known key, and a stray key would just sit
      // there unread.
      event.type in current ? { ...current, [event.type]: current[event.type] + 1 } : current,
    )
  }, [])

  const status = useStream(onEvent)
  const value = useMemo(() => ({ status, revisions }), [status, revisions])

  return <StreamContext.Provider value={value}>{children}</StreamContext.Provider>
}

/** How many events of `type` have arrived. Feed it to `usePolling`'s `refreshOn`. */
export function useRevision(type: StreamEventType): number {
  return useContext(StreamContext).revisions[type]
}

export function useStreamStatus(): StreamStatus {
  return useContext(StreamContext).status
}
