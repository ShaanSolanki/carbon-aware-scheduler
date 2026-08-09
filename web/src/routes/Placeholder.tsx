/**
 * A view that has not been built yet, saying so.
 *
 * Replaced view by view in T5.5. It exists so the shell can be navigated and screenshotted
 * now, and because an empty route during a demo is indistinguishable from a broken one.
 */

interface Props {
  view: string
  task: string
}

export function Placeholder({ view, task }: Props) {
  return (
    <section className="rounded-lg border border-[--color-line] bg-[--color-surface] p-6">
      <h1 className="text-lg font-semibold">{view}</h1>
      <p className="mt-2 text-sm text-[--color-ink-muted]">
        {task ? `Built in ${task}.` : 'No such view.'}
      </p>
    </section>
  )
}
