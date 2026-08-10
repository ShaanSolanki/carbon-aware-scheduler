/**
 * View 2 — the 48-hour forecast (T5.5, RESULTS-CONTRACT §3).
 *
 * A q50 line inside a shaded q10-q90 band. **The band is the point of this view**: it is
 * the visual proof that uncertainty is modelled rather than assumed away, and it is what
 * the Deadline Safety Guard sizes its margin from (D-027). A single line would imply a
 * confidence the model does not have — and T2.4 found the raw interval covering only 65%
 * of observations before conformal calibration brought it to 80.5%.
 *
 * The response's own `calibrated` and `degraded` flags are surfaced, because a forecast
 * from the no-weather fallback variant has different error bars and a viewer comparing it
 * with a healthy one deserves to know.
 */

import {
  Area,
  ComposedChart,
  Legend,
  Line,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'

import { api, type Forecast as ForecastData } from '@/api/client'
import { EmptyState, ErrorState, Metric, Panel, Skeleton, StaleNotice } from '@/components/Panel'
import { clock, intensity } from '@/lib/format'
import { usePolling } from '@/lib/usePolling'

const REGION = 'UK'

export function Forecast() {
  const { data, error, loading, reload } = usePolling(
    (signal) => api.forecast(REGION, 48, signal),
    15 * 60_000,
  )

  return (
    <Panel
      title="Forecast"
      subtitle={
        <>
          Predicted intensity for the next 48 hours. The shaded band is the{' '}
          <Metric
            label="10th-90th percentile"
            explain="An 80% prediction interval from quantile regression, corrected by split-conformal calibration. The raw interval covered only 65% of observations; calibration brought it to 80.5%. The Deadline Safety Guard sizes its margin from this width, so a wider band means jobs are dispatched earlier."
          />
          .
        </>
      }
      actions={data ? <Provenance data={data} /> : null}
    >
      {loading ? <Skeleton height={320} /> : null}
      {error && !data ? <ErrorState error={error} onRetry={reload} /> : null}
      {error && data ? <StaleNotice error={error} onRetry={reload} /> : null}

      {data ? (
        data.points.length === 0 ? (
          <EmptyState
            message="No forecast available"
            hint="No model has been trained for this region yet."
          />
        ) : (
          <Chart points={data.points} />
        )
      ) : null}
    </Panel>
  )
}

function Provenance({ data }: { data: ForecastData }) {
  return (
    <div className="text-right text-xs text-[--color-ink-muted]">
      <div>
        {data.model_variant} · {data.model_version}
      </div>
      {/* An uncalibrated interval is narrower than it should be, which makes the band look
          more confident than the model is. Saying so is the difference between a chart and
          a claim. */}
      {!data.calibrated ? (
        <div className="mt-1 text-[--color-moderate]">interval not calibrated</div>
      ) : null}
      {data.degraded ? (
        <div className="mt-1 text-[--color-moderate]">degraded: no weather input</div>
      ) : null}
    </div>
  )
}

function Chart({ points }: { points: ForecastData['points'] }) {
  // Recharts draws a band from a [low, high] tuple. Points with no interval — an
  // uncalibrated model returns q50 only — get `null`, which leaves a gap in the band
  // rather than silently collapsing it onto the line and implying zero uncertainty.
  const series = points.map((p) => ({
    ts: p.ts,
    q50: p.q50,
    band: p.q10 !== null && p.q90 !== null ? ([p.q10, p.q90] as [number, number]) : null,
  }))

  // Computed rather than left to Recharts' `'dataMin - 20'` string form. With an
  // array-valued dataKey on the same axis as a plain one, that expression produced a
  // scale whose ticks were neither sorted nor round — the axis read 41.4, 51.0, 96.0,
  // 41.0 from top to bottom, which is not a scale at all. Taking the extremes across
  // both the line and the band explicitly is also the only way to guarantee the band is
  // never clipped by an axis fitted to the line alone.
  const values = points.flatMap((p) => [p.q50, p.q10, p.q90].filter((v): v is number => v !== null))
  const low = Math.max(0, Math.floor((Math.min(...values) - 20) / 10) * 10)
  const high = Math.ceil((Math.max(...values) + 20) / 10) * 10

  return (
    <div className="h-80">
      <ResponsiveContainer width="100%" height="100%">
        <ComposedChart data={series} margin={{ top: 8, right: 8, bottom: 0, left: 0 }}>
          <XAxis
            dataKey="ts"
            tickFormatter={clock}
            stroke="var(--color-ink-muted)"
            fontSize={12}
            minTickGap={48}
          />
          <YAxis
            stroke="var(--color-ink-muted)"
            fontSize={12}
            width={44}
            domain={[low, high]}
            allowDecimals={false}
          />
          <Tooltip
            contentStyle={{
              background: 'var(--color-surface)',
              border: '1px solid var(--color-line)',
              borderRadius: 8,
            }}
            labelFormatter={clock}
            formatter={(value: number | [number, number], name: string) =>
              Array.isArray(value)
                ? [`${Math.round(value[0])} – ${Math.round(value[1])}`, 'q10–q90']
                : [intensity(value), name]
            }
          />
          <Legend wrapperStyle={{ fontSize: 12 }} />
          <Area
            dataKey="band"
            name="q10–q90"
            stroke="none"
            fill="var(--color-moderate)"
            fillOpacity={0.18}
            connectNulls={false}
          />
          <Line
            type="monotone"
            dataKey="q50"
            name="Forecast (q50)"
            stroke="var(--color-moderate)"
            strokeWidth={2}
            dot={false}
          />
        </ComposedChart>
      </ResponsiveContainer>
    </div>
  )
}
