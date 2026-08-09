/**
 * View 4 — dispatches plotted over the intensity curve (T5.5).
 *
 * **This is the artifact the project is judged on.** Every other view reports a number;
 * this one shows the mechanism. A viewer who understands nothing else should be able to
 * look at it and see that the dots sit in the troughs — that the scheduler waited, and
 * what it waited for.
 *
 * Two things it deliberately does *not* do:
 *
 * - It does not draw the forecast. The curve is measured intensity, so a dispatch sitting
 *   in a trough is evidence about what actually happened rather than about what the model
 *   believed at the time. Overlaying the forecast would make the placements look better
 *   than they were whenever the forecast was wrong, which is precisely the case worth
 *   being honest about.
 * - It does not hide forced dispatches. A job the Deadline Safety Guard pushed out at a
 *   bad moment is drawn in the dirty colour, in the peak, where it belongs. Those points
 *   are the cost of the deadline guarantee, and a timeline showing only the flattering
 *   placements would be an advert rather than a result.
 */

import {
  Area,
  ComposedChart,
  Legend,
  ResponsiveContainer,
  Scatter,
  Tooltip,
  XAxis,
  YAxis,
  ZAxis,
} from 'recharts'

import { api, type IntensityPoint, type Job } from '@/api/client'
import { EmptyState, ErrorState, Panel, Skeleton } from '@/components/Panel'
import { band, clock, intensity as formatIntensity, stamp } from '@/lib/format'
import { usePolling } from '@/lib/usePolling'

const REGION = 'UK'
const WINDOW_H = 48

export function Timeline() {
  const curve = usePolling((signal) => api.intensity(REGION, WINDOW_H, signal), 60_000)
  const dispatched = usePolling(
    (signal) => api.jobs({ state: 'COMPLETED', limit: 500, signal }),
    60_000,
  )
  const running = usePolling(
    (signal) => api.jobs({ state: 'RUNNING', limit: 500, signal }),
    60_000,
  )

  const error = curve.error ?? dispatched.error ?? running.error
  const loading = curve.loading || dispatched.loading || running.loading

  const jobs = [...(dispatched.data?.jobs ?? []), ...(running.data?.jobs ?? [])]
  const points = curve.data?.points ?? []

  return (
    <Panel
      title="Dispatch timeline"
      subtitle={`When each job actually ran, over the measured intensity of the last ${WINDOW_H} hours.`}
    >
      {loading ? <Skeleton height={360} /> : null}
      {error ? <ErrorState error={error} onRetry={curve.reload} /> : null}

      {!loading && !error ? (
        points.length === 0 ? (
          <EmptyState
            message="No intensity history"
            hint="The collector has not stored readings for this region yet."
          />
        ) : (
          <>
            <Chart points={points} jobs={jobs} />
            <Legendary jobs={jobs} />
          </>
        )
      ) : null}
    </Panel>
  )
}

/** A dispatch, positioned on the curve. */
interface Marker {
  x: number
  y: number
  ref: string
  forced: boolean
  at: string
}

/**
 * Place each dispatch at the intensity that was measured when it ran.
 *
 * Reading the y-value off the curve rather than storing it on the job means a marker can
 * never sit somewhere the curve does not go — the two series are drawn from one source, so
 * they cannot disagree. Jobs outside the window are dropped rather than clamped to the
 * edge, since a marker pinned to the left axis would read as a dispatch that happened at
 * the start of the window.
 */
function markers(points: readonly IntensityPoint[], jobs: readonly Job[]): Marker[] {
  if (points.length === 0) return []

  const times = points.map((p) => new Date(p.ts).getTime())
  const first = times[0] as number
  const last = times[times.length - 1] as number

  const found: Marker[] = []
  for (const job of jobs) {
    if (!job.dispatched_at) continue
    const at = new Date(job.dispatched_at).getTime()
    if (at < first || at > last) continue

    // Nearest reading, not interpolated: the underlying signal is a half-hourly step, and
    // interpolating would invent a value the grid never reported.
    let nearest = 0
    for (let i = 1; i < times.length; i += 1) {
      if (Math.abs((times[i] as number) - at) < Math.abs((times[nearest] as number) - at)) {
        nearest = i
      }
    }

    found.push({
      x: at,
      y: (points[nearest] as IntensityPoint).intensity,
      ref: job.external_ref ?? job.job_id.slice(0, 8),
      // A dispatch at or past the guard's bound is one the guard forced. Derived from the
      // same field the queue view counts down, so the two screens cannot disagree about
      // which jobs ran out of slack.
      forced:
        job.latest_safe_start !== null && at >= new Date(job.latest_safe_start).getTime() - 60_000,
      at: job.dispatched_at,
    })
  }
  return found
}

function Chart({ points, jobs }: { points: readonly IntensityPoint[]; jobs: readonly Job[] }) {
  const curve = points.map((p) => ({ x: new Date(p.ts).getTime(), y: p.intensity }))
  const placed = markers(points, jobs)
  const chosen = placed.filter((m) => !m.forced)
  const forced = placed.filter((m) => m.forced)

  return (
    <div className="h-96">
      <ResponsiveContainer width="100%" height="100%">
        <ComposedChart margin={{ top: 8, right: 8, bottom: 0, left: 0 }}>
          <defs>
            <linearGradient id="timelineFill" x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stopColor="var(--color-moderate)" stopOpacity={0.28} />
              <stop offset="100%" stopColor="var(--color-moderate)" stopOpacity={0.02} />
            </linearGradient>
          </defs>

          {/* A shared numeric time axis, so the scatter and the area land on the same
              scale. A category axis would space the markers evenly regardless of when they
              happened, which would quietly destroy the only claim this chart makes. */}
          <XAxis
            type="number"
            dataKey="x"
            domain={['dataMin', 'dataMax']}
            scale="time"
            tickFormatter={(value: number) => clock(new Date(value).toISOString())}
            stroke="var(--color-ink-muted)"
            fontSize={12}
            minTickGap={48}
          />
          <YAxis
            type="number"
            dataKey="y"
            stroke="var(--color-ink-muted)"
            fontSize={12}
            width={44}
            domain={['dataMin - 20', 'dataMax + 20']}
          />
          <ZAxis range={[70, 70]} />

          <Tooltip
            cursor={{ strokeDasharray: '3 3' }}
            contentStyle={{
              background: 'var(--color-surface)',
              border: '1px solid var(--color-line)',
              borderRadius: 8,
            }}
            content={<Hint />}
          />
          <Legend wrapperStyle={{ fontSize: 12 }} />

          <Area
            data={curve}
            dataKey="y"
            name="Measured intensity"
            type="monotone"
            stroke="var(--color-moderate)"
            strokeWidth={2}
            fill="url(#timelineFill)"
            isAnimationActive={false}
          />
          <Scatter
            data={chosen}
            name="Dispatched by choice"
            fill="var(--color-clean)"
            isAnimationActive={false}
          />
          <Scatter
            data={forced}
            name="Forced by deadline"
            fill="var(--color-dirty)"
            shape="triangle"
            isAnimationActive={false}
          />
        </ComposedChart>
      </ResponsiveContainer>
    </div>
  )
}

/** Recharts hands the tooltip whichever series was hit — a curve point or a marker. The
 *  union is explicit so the `in` check below actually narrows instead of collapsing the
 *  curve branch to `never`. */
type HitPoint = Marker | { y: number }

interface HintPayload {
  payload?: HitPoint
}

/**
 * A tooltip that names the job.
 *
 * The default would say "y: 143", which is the one thing already obvious from the
 * position. What a viewer wants from a marker is which job it was and whether it chose
 * that moment.
 */
function Hint({ active, payload }: { active?: boolean; payload?: HintPayload[] }) {
  const first = payload?.[0]?.payload
  if (!active || !first) return null

  if (!('ref' in first)) {
    return (
      <div className="rounded-lg border border-[--color-line] bg-[--color-surface] px-3 py-2 text-sm">
        {formatIntensity(first.y)}
      </div>
    )
  }

  return (
    <div className="rounded-lg border border-[--color-line] bg-[--color-surface] px-3 py-2 text-sm">
      <div className="font-medium">{first.ref}</div>
      <div className="text-[--color-ink-muted]">{stamp(first.at)}</div>
      <div className="text-[--color-ink-muted]">
        {formatIntensity(first.y)} · {band(first.y)}
      </div>
      <div className="mt-1" style={{ color: first.forced ? 'var(--color-dirty)' : 'var(--color-clean)' }}>
        {first.forced ? 'forced by the deadline guard' : 'placed by the solver'}
      </div>
    </div>
  )
}

/**
 * The count of forced dispatches, stated in words under the chart.
 *
 * Red triangles in a peak are easy to skim past. The number is the honest summary of what
 * the deadline guarantee cost, and it belongs next to the picture rather than three
 * screens away in the stats view.
 */
function Legendary({ jobs }: { jobs: readonly Job[] }) {
  const dispatched = jobs.filter((job) => job.dispatched_at !== null)
  if (dispatched.length === 0) return null

  const forced = dispatched.filter(
    (job) =>
      job.latest_safe_start !== null &&
      job.dispatched_at !== null &&
      new Date(job.dispatched_at).getTime() >= new Date(job.latest_safe_start).getTime() - 60_000,
  ).length

  return (
    <p className="mt-4 text-sm text-[--color-ink-muted]">
      {dispatched.length} dispatches in this window, {forced} of them forced by the deadline
      guard. Forced dispatches are the price of never missing a deadline — they are shown, not
      filtered out.
    </p>
  )
}
