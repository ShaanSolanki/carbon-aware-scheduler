/**
 * The typed API client (T5.4).
 *
 * Every response type comes from `schema.d.ts`, which is generated from the backend's own
 * OpenAPI document. **That is the whole point of this file existing rather than a handful
 * of `fetch` calls**: when a response shape changes, this stops compiling. Without it, the
 * dashboard finds out at runtime, on a projector, as a blank panel.
 *
 * Regenerate with `npm run api` after `uv run python scripts/generate_openapi.py`.
 * Neither step needs a running server.
 */

import type { paths } from './schema'

/** Relative by default: the dashboard is served from the API in production, and Vite
 *  proxies `/v1` in development. A hard-coded `http://localhost:8000` would work on one
 *  machine and nowhere else. */
const BASE = import.meta.env['VITE_API_BASE'] ?? ''

type Json200<P extends keyof paths, M extends keyof paths[P]> = paths[P][M] extends {
  responses: { 200: { content: { 'application/json': infer T } } }
}
  ? T
  : never

export type Stats = Json200<'/v1/stats', 'get'>
export type Forecast = Json200<'/v1/forecast', 'get'>
export type Health = Json200<'/healthz', 'get'>
export type Intensity = Json200<'/v1/intensity', 'get'>
export type JobList = Json200<'/v1/jobs', 'get'>

/** The element types, so a view can name a row without re-deriving the path each time. */
export type IntensityPoint = Intensity['points'][number]
export type ForecastPoint = Forecast['points'][number]
export type Job = JobList['jobs'][number]
export type RegionStats = Stats['by_region'][number]

/** A failed request, carrying enough to render a useful error state rather than "oops". */
export class ApiError extends Error {
  constructor(
    readonly status: number,
    readonly detail: string,
    readonly path: string,
  ) {
    super(`${path} failed (${status}): ${detail}`)
    this.name = 'ApiError'
  }
}

interface RequestOptions {
  signal?: AbortSignal
  query?: Record<string, string | number | undefined>
}

async function get<T>(path: string, options: RequestOptions = {}): Promise<T> {
  const url = new URL(`${BASE}${path}`, window.location.origin)
  for (const [key, value] of Object.entries(options.query ?? {})) {
    if (value !== undefined) url.searchParams.set(key, String(value))
  }

  let response: Response
  try {
    response = await fetch(url, {
      signal: options.signal ?? null,
      headers: { accept: 'application/json' },
    })
  } catch (cause) {
    // A network failure is not an HTTP status, and rendering it as one ("Error 0") tells
    // the viewer nothing. Status 0 is reserved here for "never reached the server".
    if (cause instanceof DOMException && cause.name === 'AbortError') throw cause
    throw new ApiError(0, 'could not reach the API', path)
  }

  if (!response.ok) {
    // RFC7807 problem+json is what this API returns for its own errors (CONVENTIONS §3),
    // so the human-readable `detail` is usually right there. Falling back to the status
    // text keeps a proxy's 502 from rendering as an empty message.
    let detail = response.statusText
    try {
      const body = (await response.json()) as { detail?: string }
      if (typeof body.detail === 'string') detail = body.detail
    } catch {
      /* not JSON; the status text stands */
    }
    throw new ApiError(response.status, detail, path)
  }

  return (await response.json()) as T
}

export const api = {
  stats: (signal?: AbortSignal): Promise<Stats> =>
    get<Stats>('/v1/stats', signal ? { signal } : {}),

  forecast: (region: string, horizonH = 48, signal?: AbortSignal): Promise<Forecast> =>
    get<Forecast>('/v1/forecast', {
      query: { region, horizon_h: horizonH },
      ...(signal ? { signal } : {}),
    }),

  intensity: (region: string, hours = 24, signal?: AbortSignal): Promise<Intensity> =>
    get<Intensity>('/v1/intensity', {
      query: { region, hours },
      ...(signal ? { signal } : {}),
    }),

  /** `state` filters server-side. An unrecognised state comes back as an empty list with
   *  `unknown_state: true` rather than an error — see the router for why. */
  jobs: (
    options: { state?: string; limit?: number; signal?: AbortSignal } = {},
  ): Promise<JobList> =>
    get<JobList>('/v1/jobs', {
      query: { state: options.state, limit: options.limit },
      ...(options.signal ? { signal: options.signal } : {}),
    }),

  health: (signal?: AbortSignal): Promise<Health> =>
    get<Health>('/healthz', signal ? { signal } : {}),
}
