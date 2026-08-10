/**
 * View 5 — cumulative avoided emissions (T5.5).
 *
 * The headline number, and the three figures that stop it being read alone.
 *
 * `deadline_violations`, `negative_jobs` and `rejected_jobs` are rendered beside the
 * saving with the same weight, not tucked into a footnote — for the reason
 * `stats_router` states in its own docstring: a scheduler can hit any carbon target by
 * missing deadlines, and any deadline record by refusing work. A dashboard that shows the
 * saving alone is measuring the wrong thing convincingly.
 *
 * `negative_jobs` in particular is a count of jobs that ended up *dirtier* than running
 * immediately would have been. That happens — a forecast can be wrong — and the honest
 * response is to show it rather than to floor the total at zero.
 */

import { api, type RegionStats, type Stats } from '@/api/client'
import { ErrorState, Metric, Panel, Skeleton, StaleNotice } from '@/components/Panel'
import { carbon, hours, share } from '@/lib/format'
import { useRevision } from '@/lib/stream'
import { usePolling } from '@/lib/usePolling'

export function Savings() {
  // Totals only move when a job completes, which is a job_state event.
  const { data, error, loading, reload } = usePolling(
    (signal) => api.stats(signal),
    60_000,
    useRevision('job_state'),
  )

  return (
    <div className="flex flex-col gap-4">
      <Panel
        title="Cumulative avoided"
        subtitle="Measured against what each job would have emitted had it run on submission."
      >
        {loading ? <Skeleton height={200} /> : null}
        {error && !data ? <ErrorState error={error} onRetry={reload} /> : null}
        {error && data ? <StaleNotice error={error} onRetry={reload} /> : null}
        {data ? <Headline data={data} /> : null}
      </Panel>

      {data && data.by_region.length > 0 ? (
        <Panel title="By region" subtitle="Where the saving came from.">
          <RegionTable regions={data.by_region} />
        </Panel>
      ) : null}
    </div>
  )
}

function Headline({ data }: { data: Stats }) {
  // Zero jobs is not zero saving — it is no evidence. Rendering "0.0 gCO₂e avoided,
  // 0% reduction" against an empty system reads as a result, and it is not one.
  if (data.jobs === 0) {
    return (
      <div className="rounded-md border border-dashed border-[--color-line] p-8 text-center">
        <p className="text-sm font-medium">No completed jobs yet</p>
        <p className="mt-1 text-sm text-[--color-ink-muted]">
          Attribution runs when a job finishes. Nothing has been measured, which is not the same as
          nothing having been saved.
        </p>
      </div>
    )
  }

  const positive = data.avoided_gco2 >= 0

  return (
    <div className="flex flex-col gap-6">
      <div className="flex flex-wrap items-baseline gap-x-4 gap-y-1">
        <span
          className="text-5xl font-semibold tabular-nums"
          style={{
            color: positive ? 'var(--color-clean)' : 'var(--color-dirty)',
          }}
        >
          {carbon(data.avoided_gco2)}
        </span>
        <span className="text-[--color-ink-muted]">
          avoided across {data.jobs} {data.jobs === 1 ? 'job' : 'jobs'}
        </span>
        <span className="rounded-full bg-[--color-surface-muted] px-2.5 py-0.5 text-sm tabular-nums">
          {share(data.saving_share)} reduction
        </span>
      </div>

      <dl className="grid grid-cols-2 gap-4 sm:grid-cols-4">
        <Figure
          label="Actual"
          explain="What the completed jobs actually emitted, integrating measured grid intensity over the interval each one really ran for."
          value={carbon(data.actual_gco2)}
        />
        <Figure
          label="Counterfactual"
          explain="What the same jobs would have emitted had each run immediately on submission instead of being deferred. Built from measured intensity, never from the forecast — otherwise the saving would partly measure the model rather than the grid."
          value={carbon(data.counterfactual_gco2)}
        />
        <Figure
          label="Mean slack"
          explain="Average time between a job's deadline and the earliest it could have finished. Slack is the raw material the scheduler spends: no slack, no room to wait for cleaner power."
          value={hours(data.mean_slack_h)}
        />
        <Figure
          label="Slack consumed"
          explain="Total delay actually taken across all jobs. The cost side of the trade — this is what the carbon saving was bought with."
          value={hours(data.slack_consumed_h)}
        />
      </dl>

      <Honesty data={data} />
    </div>
  )
}

function Figure({ label, explain, value }: { label: string; explain: string; value: string }) {
  return (
    <div className="rounded-md border border-[--color-line] p-3">
      <dt className="text-sm text-[--color-ink-muted]">
        <Metric label={label} explain={explain} />
      </dt>
      <dd className="mt-1 font-medium tabular-nums">{value}</dd>
    </div>
  )
}

/** The three figures that qualify the headline. Always rendered, never conditionally. */
function Honesty({ data }: { data: Stats }) {
  const rows = [
    {
      label: 'Deadline violations',
      value: data.deadline_violations,
      // The project's central claim. Anything other than zero is the result, not a detail.
      bad: data.deadline_violations > 0,
      note: 'Jobs that finished after their deadline. The guarantee this system is built on.',
      explain:
        'The central claim of the project: zero, under every fault the property suite injects. Anything else is the headline result, not a footnote — a scheduler can hit any carbon target by simply missing deadlines.',
    },
    {
      label: 'Jobs that lost',
      value: data.negative_jobs,
      bad: data.negative_jobs > 0,
      note: 'Deferred and ended up dirtier than running immediately. Counted, not floored at zero.',
      explain:
        'Jobs where waiting made things worse, because the forecast was wrong. They are summed into the total with their real negative sign rather than clamped to zero, so the headline figure is a net result and not a best case.',
    },
    {
      label: 'Rejected at submission',
      value: data.rejected_jobs,
      bad: false,
      note: 'Refused because they could never meet their deadline. Refusing work is a way to fake a good record.',
      explain:
        'Jobs rejected at submission because no placement could meet the deadline. Shown because refusing awkward work is the other way to manufacture a perfect deadline record, and a reader needs to see it was not done here.',
    },
  ]

  return (
    <div>
      <h2 className="mb-2 text-sm font-medium text-[--color-ink-muted]">
        Read the number above with these
      </h2>
      <div className="grid gap-3 sm:grid-cols-3">
        {rows.map((row) => (
          <div key={row.label} className="rounded-md border border-[--color-line] p-3">
            <div className="flex items-baseline gap-2">
              <span
                className="text-2xl font-semibold tabular-nums"
                style={row.bad ? { color: 'var(--color-dirty)' } : undefined}
              >
                {row.value}
              </span>
              <span className="text-sm">
                <Metric label={row.label} explain={row.explain} />
              </span>
            </div>
            <p className="mt-1 text-xs text-[--color-ink-muted]">{row.note}</p>
          </div>
        ))}
      </div>
      {!data.healthy ? (
        <p className="mt-3 text-sm" style={{ color: 'var(--color-dirty)' }}>
          The backend reports this result set as unhealthy. Treat the headline figure as
          provisional.
        </p>
      ) : null}
    </div>
  )
}

function RegionTable({ regions }: { regions: readonly RegionStats[] }) {
  return (
    <div className="overflow-x-auto">
      <table className="w-full min-w-[640px] text-sm">
        <thead className="text-left text-[--color-ink-muted]">
          <tr className="border-b border-[--color-line]">
            <th className="py-2 pr-4 font-medium">Region</th>
            <th className="py-2 pr-4 font-medium">Jobs</th>
            <th className="py-2 pr-4 font-medium">Avoided</th>
            <th className="py-2 pr-4 font-medium">Reduction</th>
            <th className="py-2 pr-4 font-medium">Mean slack</th>
            <th className="py-2 font-medium">Lost</th>
          </tr>
        </thead>
        <tbody>
          {regions.map((region) => (
            <tr key={region.region} className="border-b border-[--color-line] last:border-0">
              <td className="py-2 pr-4 font-medium">{region.region}</td>
              <td className="py-2 pr-4 tabular-nums">{region.jobs}</td>
              <td
                className="py-2 pr-4 tabular-nums"
                style={region.avoided_gco2 < 0 ? { color: 'var(--color-dirty)' } : undefined}
              >
                {carbon(region.avoided_gco2)}
              </td>
              <td className="py-2 pr-4 tabular-nums">{share(region.saving_share)}</td>
              <td className="py-2 pr-4 tabular-nums">{hours(region.mean_slack_h)}</td>
              <td
                className="py-2 tabular-nums"
                style={region.negative_jobs > 0 ? { color: 'var(--color-dirty)' } : undefined}
              >
                {region.negative_jobs}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}
