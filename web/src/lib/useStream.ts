/**
 * Live updates over SSE, with reconnect and backoff (T5.6).
 *
 * **This makes the dashboard prompt. It does not make it correct.** Every view still
 * polls, and the poll is the source of truth — an event here only says "something changed,
 * refetch now". That split is deliberate: Redis pub/sub drops messages when nobody is
 * subscribed and never replays them, so a dashboard that rendered straight from this
 * stream would silently drift the first time it reconnected. Treating events purely as a
 * nudge means a missed message costs at most one polling interval of staleness.
 *
 * The browser's own `EventSource` reconnect is not enough on its own. It retries at a
 * fixed interval forever, which means every dashboard in a room hammers the API in
 * lockstep the moment it restarts. This adds exponential backoff with jitter, and gives up
 * announcing itself as connected so the UI can say so.
 */

import { useEffect, useRef, useState } from 'react'

/** Matches `cas.core.events.EventType`. */
export type StreamEventType = 'job_state' | 'plan' | 'intensity'

export interface StreamEvent {
  type: StreamEventType
  ts: string
  [key: string]: unknown
}

export type StreamStatus = 'connecting' | 'open' | 'retrying' | 'unavailable'

const BASE_DELAY_MS = 1000
const MAX_DELAY_MS = 30_000

/**
 * Give up on a connection that has been silent for this long.
 *
 * The server sends a `ping` event every 15s, so 40s is two missed heartbeats plus slack.
 *
 * **This watchdog is not belt-and-braces; without it the status indicator lies.** Behind a
 * proxy, killing the API leaves the client's socket open with nothing on it — the browser
 * fires no `error`, so `EventSource` never reconnects and the dashboard reports "Live"
 * indefinitely while every request behind it fails. Silence is the only signal available,
 * and it is only available because the heartbeat is a named event rather than an SSE
 * comment (comments are never surfaced to JavaScript).
 */
const SILENCE_TIMEOUT_MS = 40_000

/**
 * Subscribe to `/v1/stream` and call `onEvent` for each event.
 *
 * `onEvent` is held in a ref, so passing an inline arrow — which every caller does — does
 * not tear down and rebuild the connection on every render.
 */
export function useStream(onEvent: (event: StreamEvent) => void): StreamStatus {
  const [status, setStatus] = useState<StreamStatus>('connecting')
  const handler = useRef(onEvent)
  handler.current = onEvent

  useEffect(() => {
    let source: EventSource | null = null
    let timer: number | undefined
    let watchdog: number | undefined
    let attempt = 0
    let cancelled = false
    let lastSeen = Date.now()

    /** Tear the connection down and schedule a reconnect with backoff. */
    const drop = () => {
      source?.close()
      if (cancelled) return
      setStatus('retrying')

      // Full jitter. Without it, every open dashboard reconnects on the same schedule
      // after an API restart and arrives as a thundering herd.
      const backoff = Math.min(BASE_DELAY_MS * 2 ** attempt, MAX_DELAY_MS)
      attempt += 1
      timer = window.setTimeout(connect, Math.random() * backoff)
    }

    const connect = () => {
      if (cancelled) return
      lastSeen = Date.now()
      source = new EventSource('/v1/stream')

      source.addEventListener('open', () => {
        attempt = 0
        lastSeen = Date.now()
        setStatus('open')
      })

      // Heartbeat. Carries no information beyond "this connection is still alive", which
      // is the entire point — see `SILENCE_TIMEOUT_MS`.
      source.addEventListener('ping', () => {
        lastSeen = Date.now()
      })

      // The server sends this and closes when it has no event bus configured. Reconnecting
      // would be a pointless loop against a server that has already said it cannot help,
      // so the status goes to `unavailable` and stays there; the views keep polling.
      source.addEventListener('unavailable', () => {
        cancelled = true
        setStatus('unavailable')
        source?.close()
      })

      source.addEventListener('message', (event) => {
        lastSeen = Date.now()
        try {
          handler.current(JSON.parse((event as MessageEvent<string>).data) as StreamEvent)
        } catch {
          // A malformed frame is not worth tearing the connection down for. The next
          // poll will pick up whatever it was going to tell us anyway.
        }
      })

      source.addEventListener('error', () => {
        // EventSource fires `error` for both a dropped connection and a failed connect,
        // and retries by itself. Closing first means the backoff below is the only thing
        // scheduling reconnects, rather than racing the browser's own fixed-interval one.
        drop()
      })
    }

    connect()

    // Checked far more often than the timeout itself, so the indicator turns over within a
    // few seconds of the deadline rather than up to a whole period late.
    watchdog = window.setInterval(() => {
      if (cancelled || source === null) return
      if (Date.now() - lastSeen > SILENCE_TIMEOUT_MS) drop()
    }, 5000)

    return () => {
      cancelled = true
      window.clearTimeout(timer)
      window.clearInterval(watchdog)
      source?.close()
    }
  }, [])

  return status
}
