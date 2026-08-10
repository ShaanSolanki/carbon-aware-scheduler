/**
 * View 1 — the live carbon signal (T5.5, RESULTS-CONTRACT §3).
 *
 * Current intensity with a 24-hour sparkline. The simplest view, and the one that makes
 * the premise of the whole project visible in one glance: the number moves.
 */

import {
  Area,
  AreaChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'

import { api, type IntensityPoint } from '@/api/client'
import { EmptyState, ErrorState, Metric, Panel, Skeleton, StaleNotice } from '@/components/Panel'
import { band, clock, intensity } from '@/lib/format'
import { useRevision } from '@/lib/stream'
import { usePolling } from '@/lib/usePolling'

const REGION = 'UK'

const BAND_COLOUR = {
  clean: 'var(--color-clean)',
  moderate: 'var(--color-moderate)',
  dirty: 'var(--color-dirty)',
} as const

export function LiveSignal() {
  const { data, error, loading, reload } = usePolling(
    (signal) => api.intensity(REGION, 24, signal),
    60_000,
    useRevision('intensity'),
  )

  return (
    <Panel
      title="Live carbon signal"
      subtitle={`Observed grid intensity for ${REGION}, last 24 hours. Measured, not forecast.`}
    >
      {loading ? <Skeleton height={280} /> : null}
      {/* Only when nothing has ever loaded. A failed *refresh* keeps the chart and adds a
          notice above it — see `StaleNotice`. */}
      {error && !data ? <ErrorState error={error} onRetry={reload} /> : null}
      {error && data ? <StaleNotice error={error} onRetry={reload} /> : null}

      {data ? (
        data.points.length === 0 ? (
          <EmptyState
            message="No observations yet"
            hint="The collector has not stored any readings for this region."
          />
        ) : (
          <>
            <Current value={data.current?.intensity ?? null} at={data.current?.ts ?? null} />
            <Sparkline points={data.points} />
          </>
        )
      ) : null}
    </Panel>
  )
}

function Current({ value, at }: { value: number | null; at: string | null }) {
  if (value === null) return null
  const tone = band(value)

  return (
    <div className="mb-6 flex flex-wrap items-baseline gap-x-4 gap-y-1">
      <span className="text-5xl font-semibold tabular-nums" style={{ color: BAND_COLOUR[tone] }}>
        {Math.round(value)}
      </span>
      <span className="text-[--color-ink-muted]">gCO₂/kWh</span>
      {/* The band is stated in words as well as colour. Roughly one man in twelve cannot
          reliably separate the green from the red, and a viva panel is not the place to
          find that out. */}
      <span className="rounded-full bg-[--color-surface-muted] px-2.5 py-0.5 text-sm capitalize">
        <Metric
          label={tone}
          explain="Clean below 150 gCO2/kWh, moderate below 300, dirty above. Thresholds are presentation only — the scheduler optimises against the continuous value, never against these bands."
        />
      </span>
      {at ? <span className="text-sm text-[--color-ink-muted]">as of {clock(at)}</span> : null}
    </div>
  )
}

function Sparkline({ points }: { points: readonly IntensityPoint[] }) {
  const values = points.map((p) => p.intensity)
  const mean = values.reduce((a, b) => a + b, 0) / values.length
  // Snapped to tens so the axis reads as a scale rather than as four arbitrary readings.
  const low = Math.max(0, Math.floor((Math.min(...values) - 20) / 10) * 10)
  const high = Math.ceil((Math.max(...values) + 20) / 10) * 10

  return (
    <div className="h-64">
      <ResponsiveContainer width="100%" height="100%">
        <AreaChart
          data={points as IntensityPoint[]}
          margin={{ top: 8, right: 8, bottom: 0, left: 0 }}
        >
          <defs>
            <linearGradient id="intensityFill" x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stopColor="var(--color-moderate)" stopOpacity={0.35} />
              <stop offset="100%" stopColor="var(--color-moderate)" stopOpacity={0.02} />
            </linearGradient>
          </defs>
          <XAxis
            dataKey="ts"
            tickFormatter={clock}
            stroke="var(--color-ink-muted)"
            fontSize={12}
            minTickGap={40}
          />
          <YAxis
            stroke="var(--color-ink-muted)"
            fontSize={12}
            width={44}
            // Not zero-based. The interesting range is 80-260 gCO₂/kWh, and starting at
            // zero would flatten the very variation this project is about into a
            // near-straight line (D-023 — the real swing is 1.46x, not 3x).
            domain={[low, high]}
            allowDecimals={false}
          />
          <ReferenceLine
            y={mean}
            stroke="var(--color-ink-muted)"
            strokeDasharray="4 4"
            label={{
              value: '24h mean',
              position: 'insideTopLeft',
              fontSize: 11,
            }}
          />
          <Tooltip
            contentStyle={{
              background: 'var(--color-surface)',
              border: '1px solid var(--color-line)',
              borderRadius: 8,
            }}
            labelFormatter={clock}
            formatter={(value: number) => [intensity(value), 'Intensity']}
          />
          <Area
            type="monotone"
            dataKey="intensity"
            stroke="var(--color-moderate)"
            strokeWidth={2}
            fill="url(#intensityFill)"
          />
        </AreaChart>
      </ResponsiveContainer>
    </div>
  )
}
