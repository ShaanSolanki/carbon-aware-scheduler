/** Shell: navigation, theme toggle, and the outlet the five views render into. */

import { NavLink, Outlet } from 'react-router-dom'

import { ThemeToggle } from './ThemeToggle'

const VIEWS = [
  { to: '/', label: 'Live signal', end: true },
  { to: '/forecast', label: 'Forecast' },
  { to: '/queue', label: 'Deferred queue' },
  { to: '/timeline', label: 'Dispatch timeline' },
  { to: '/savings', label: 'Avoided' },
] as const

export function Layout() {
  return (
    <div className="flex min-h-full flex-col">
      <header className="border-b border-[--color-line] bg-[--color-surface]">
        <div className="mx-auto flex max-w-[1280px] flex-wrap items-center gap-x-6 gap-y-2 px-4 py-3">
          <span className="font-semibold">Carbon-Aware Scheduler</span>

          {/* Wraps rather than scrolls: the DoD is 1366x768, where five tabs plus a title
              fit on one line with nothing to spare, and a horizontal scrollbar on a
              projector is a navigation item nobody knows exists. */}
          <nav className="flex flex-wrap gap-1 text-sm">
            {VIEWS.map((view) => (
              <NavLink
                key={view.to}
                to={view.to}
                end={'end' in view ? view.end : false}
                className={({ isActive }) =>
                  [
                    'rounded-md px-3 py-1.5 transition-colors',
                    isActive
                      ? 'bg-[--color-surface-muted] font-medium'
                      : 'text-[--color-ink-muted] hover:text-[--color-ink]',
                  ].join(' ')
                }
              >
                {view.label}
              </NavLink>
            ))}
          </nav>

          <div className="ml-auto">
            <ThemeToggle />
          </div>
        </div>
      </header>

      <main className="mx-auto w-full max-w-[1280px] flex-1 p-4">
        <Outlet />
      </main>
    </div>
  )
}
