/**
 * Light/dark toggle.
 *
 * The initial theme is applied by an inline script in `index.html`, before React mounts —
 * doing it here would show one frame of the wrong theme on every load, which in a dark
 * room is a white flash the whole room sees. This component only handles the *change*.
 */

import { useCallback, useState } from 'react'

const KEY = 'cas-theme'

function isDark(): boolean {
  return document.documentElement.classList.contains('dark')
}

export function ThemeToggle() {
  const [dark, setDark] = useState(isDark)

  const toggle = useCallback(() => {
    const next = !isDark()
    document.documentElement.classList.toggle('dark', next)
    localStorage.setItem(KEY, next ? 'dark' : 'light')
    setDark(next)
  }, [])

  return (
    <button
      type="button"
      onClick={toggle}
      aria-label={dark ? 'Switch to light theme' : 'Switch to dark theme'}
      className="rounded-md border border-[--color-line] px-2.5 py-1.5 text-sm text-[--color-ink-muted] hover:text-[--color-ink]"
    >
      {dark ? '☀' : '☾'}
    </button>
  )
}
