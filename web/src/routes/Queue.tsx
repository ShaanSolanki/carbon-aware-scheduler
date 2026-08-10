/**
 * View 3 — the deferred queue (T5.5, RESULTS-CONTRACT §3).
 *
 * What is waiting, where it has been placed, and how long until the Deadline Safety Guard
 * stops caring about carbon and runs it anyway.
 *
 * **Ordered by time-until-forced, which is the order the guard itself works in.** Sorting
 * by submission time would show a different order from the one the system is actually
 * acting on, and this screen exists to let someone understand that order.
 *
 * `seconds_until_forced` comes from the API rather than being computed here, so the
 * dashboard cannot drift from the guard's own arithmetic when the margin formula changes.
 */

import { api, type Job } from '@/api/client'
import { EmptyState, ErrorState, Metric, Panel, Skeleton, StaleNotice } from '@/components/Panel'
import { hours as formatHours, stamp } from '@/lib/format'
import { useRevision } from '@/lib/stream'
import { usePolling } from '@/lib/usePolling'

export function Queue() {
  // Both job state and plan changes move this view: a job entering the queue is the first,
  // the solver moving its slot is the second.
  const jobRev = useRevision('job_state')
  const planRev = useRevision('plan')
  const rev = jobRev + planRev

  const { data, error, loading, reload } = usePolling(
    (signal) => api.jobs({ state: 'QUEUED', signal }),
    30_000,
    rev,
  )

  const scheduled = usePolling((signal) => api.jobs({ state: 'SCHEDULED', signal }), 30_000, rev)

  const jobs = [...(data?.jobs ?? []), ...(scheduled.data?.jobs ?? [])].sort(
    (a, b) => (a.seconds_until_forced ?? Infinity) - (b.seconds_until_forced ?? Infinity),
  )

  return (
    <Panel title="Deferred queue" subtitle="Jobs waiting for a cleaner window, most urgent first.">
      {loading ? <Skeleton height={240} /> : null}
      {error && !data ? <ErrorState error={error} onRetry={reload} /> : null}
      {error && data ? <StaleNotice error={error} onRetry={reload} /> : null}

      {!loading && data ? (
        jobs.length === 0 ? (
          <EmptyState
            message="No deferred jobs"
            hint="Nothing is waiting. This is a normal, healthy state."
          />
        ) : (
          <Table jobs={jobs} />
        )
      ) : null}
    </Panel>
  )
}

function Table({ jobs }: { jobs: readonly Job[] }) {
  return (
    // Scrolls inside itself rather than widening the page. At 1366x768 a seven-column
    // table does not fit, and a horizontally scrolling *page* on a projector is worse than
    // one scrolling region.
    <div className="overflow-x-auto">
      <table className="w-full min-w-[720px] text-sm">
        <thead className="text-left text-[--color-ink-muted]">
          <tr className="border-b border-[--color-line]">
            <th className="py-2 pr-4 font-medium">Job</th>
            <th className="py-2 pr-4 font-medium">State</th>
            <th className="py-2 pr-4 font-medium">Resources</th>
            <th className="py-2 pr-4 font-medium">
              <Metric
                label="Assigned slot"
                explain="Where the CP-SAT solver placed this job: the hour it expects to be cheapest in carbon terms while still meeting the deadline. Re-optimised every tick until the slot arrives."
              />
            </th>
            <th className="py-2 pr-4 font-medium">Deadline</th>
            <th className="py-2 font-medium">
              <Metric
                label="Forced dispatch in"
                explain="Time until the Deadline Safety Guard runs this job regardless of carbon. Computed from the deadline minus the duration minus a safety margin sized from forecast uncertainty, so it moves as the forecast changes."
              />
            </th>
          </tr>
        </thead>
        <tbody>
          {jobs.map((job) => (
            <tr key={job.job_id} className="border-b border-[--color-line] last:border-0">
              <td className="py-2 pr-4 font-mono text-xs">
                {job.external_ref ?? job.job_id.slice(0, 8)}
              </td>
              <td className="py-2 pr-4">{job.state}</td>
              <td className="py-2 pr-4 text-[--color-ink-muted]">
                {job.cpu_cores} cores · {job.mem_gb} GB
              </td>
              <td className="py-2 pr-4">
                {job.assigned_slot ? (
                  stamp(job.assigned_slot)
                ) : (
                  <span className="text-[--color-ink-muted]">not yet placed</span>
                )}
              </td>
              <td className="py-2 pr-4">{stamp(job.deadline)}</td>
              <td className="py-2">
                <Countdown seconds={job.seconds_until_forced} />
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}

/**
 * Time until the guard force-dispatches.
 *
 * A negative value means the bound has already passed — the guard should be dispatching it
 * on its next 60-second tick. Surfaced in red rather than clamped to zero, because on this
 * screen that is the single row an operator most needs to see: if it stays red across
 * refreshes, something is wrong with the guard itself.
 */
function Countdown({ seconds }: { seconds: number | null | undefined }) {
  if (seconds === null || seconds === undefined) {
    return <span className="text-[--color-ink-muted]">no bound set</span>
  }
  if (seconds <= 0) {
    return (
      <span className="font-medium" style={{ color: 'var(--color-dirty)' }}>
        overdue — dispatching now
      </span>
    )
  }
  const urgent = seconds < 3600
  return (
    <span style={urgent ? { color: 'var(--color-moderate)' } : undefined}>
      {formatHours(seconds / 3600)}
    </span>
  )
}
