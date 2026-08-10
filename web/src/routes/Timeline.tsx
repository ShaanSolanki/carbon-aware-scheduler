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
import { EmptyState, ErrorState, Metric, Panel, Skeleton, StaleNotice } from '@/components/Panel'
import { band, clock, intensity as formatIntensity, stamp } from '@/lib/format'
import { useRevision } from '@/lib/stream'
import { usePolling } from '@/lib/usePolling'

const REGION = 'UK'
const WINDOW_H = 48

export function Timeline() {
  const jobRev = useRevision('job_state')
  const curve = usePolling(
    (signal) => api.intensity(REGION, WINDOW_H, signal),
    60_000,
    useRevision('intensity'),
  )
  const dispatched = usePolling(
    (signal) => api.jobs({ state: 'COMPLETED', limit: 500, signal }),
    60_000,
    jobRev,
  )
  const running = usePolling(
    (signal) => api.jobs({ state: 'RUNNING', limit: 500, signal }),
    60_000,
    jobRev,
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
      {error && points.length === 0 ? <ErrorState error={error} onRetry={curve.reload} /> : null}
      {error && points.length > 0 ? <StaleNotice error={error} onRetry={curve.reload} /> : null}

      {/* Empty and populated are separate branches rather than nested, because nesting
          them under `points.length > 0` made the empty case unreachable — "no intensity
          history" would never have rendered again. */}
      {!loading && !error && points.length === 0 ? (
        <EmptyState
          message="No intensity history"
          hint="The collector has not stored readings for this region yet."
        />
      ) : null}
      {!loading && points.length > 0 ? <Chart points={points} jobs={jobs} /> : null}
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
  const curve = points.map((p) => ({
    x: new Date(p.ts).getTime(),
    y: p.intensity,
  }))
  const placed = markers(points, jobs)
  const chosen = placed.filter((m) => !m.forced)
  const forced = placed.filter((m) => m.forced)

  // Explicit, for the same reason as the forecast view: a Scatter and an Area sharing one
  // numeric axis make Recharts' `'dataMin - 20'` string domain produce unsorted,
  // non-round ticks. Markers sit on the curve by construction, so the curve's own extremes
  // bound both series.
  const values = curve.map((p) => p.y)
  const low = Math.max(0, Math.floor((Math.min(...values) - 20) / 10) * 10)
  const high = Math.ceil((Math.max(...values) + 20) / 10) * 10

  // Ticks every six hours, on the hour, stated explicitly. Left to itself Recharts places
  // them on the union of every series' x values — which here includes the dispatch
  // markers, so the axis came out irregular and overlapping ("04:53 PM" printed on top of
  // "05:53 PM"). A reader of this figure needs to know what time of day the troughs are,
  // and that requires a regular axis.
  const SIX_HOURS = 6 * 3600_000
  const first = curve[0]?.x ?? 0
  const last = curve[curve.length - 1]?.x ?? 0
  const ticks: number[] = []
  for (let t = Math.ceil(first / SIX_HOURS) * SIX_HOURS; t <= last; t += SIX_HOURS) {
    ticks.push(t)
  }

  return (
    <>
      <div className="h-96">
        <ResponsiveContainer width="100%" height="100%">
          {/* The curve is the chart's own `data`, not just the Area's. Given only per-series
            data, Recharts cannot lay out a shared time axis and emitted a single tick for
            the whole 48 hours — a dispatch timeline whose x axis has one label is not a
            timeline. The Scatter series still carry their own data. */}
          <ComposedChart data={curve} margin={{ top: 8, right: 8, bottom: 0, left: 0 }}>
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
              ticks={ticks}
              tickFormatter={(value: number) => clock(new Date(value).toISOString())}
              stroke="var(--color-ink-muted)"
              fontSize={12}
            />
            <YAxis
              type="number"
              dataKey="y"
              stroke="var(--color-ink-muted)"
              fontSize={12}
              width={44}
              domain={[low, high]}
              allowDecimals={false}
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
      <Caption plotted={placed.length} forced={forced.length} total={jobs.length} />
    </>
  )
}

/**
 * What the picture actually contains, counted from what was actually drawn.
 *
 * Derived from `placed` rather than from the job list, because the two differ: jobs
 * dispatched before the window opened have no marker. The caption previously said
 * "14 dispatches in this window" over a chart showing seven, which is the kind of caption
 * that discredits a figure — and would have gone into the thesis.
 */
function Caption({ plotted, forced, total }: { plotted: number; forced: number; total: number }) {
  if (plotted === 0) return null
  const older = total - plotted

  return (
    <p className="mt-4 text-sm text-[--color-ink-muted]">
      {plotted} {plotted === 1 ? 'dispatch' : 'dispatches'} shown, {forced} of them{' '}
      <Metric
        label="forced by the deadline guard"
        explain="Released at the deadline bound rather than at the slot the solver chose, ignoring carbon entirely, because the job had run out of slack. The guard runs independently of the optimiser, so these still happen when the solver is down or a job could not be placed."
      />
      . Forced dispatches are the price of never missing a deadline — they are shown, not filtered
      out.
      {older > 0 ? ` ${older} more ran before this window opened.` : ''}
    </p>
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
      <div
        className="mt-1"
        style={{
          color: first.forced ? 'var(--color-dirty)' : 'var(--color-clean)',
        }}
      >
        {first.forced ? 'forced by the deadline guard' : 'placed by the solver'}
      </div>
    </div>
  )
}
