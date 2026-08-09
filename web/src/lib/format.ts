/**
 * Number formatting (T5.4, tightened in T5.7).
 *
 * Centralised because the alternative is each view choosing its own precision, and a
 * dashboard showing "1234.5678 gCO2" beside "1.2 kg" reads as unfinished regardless of how
 * correct the arithmetic underneath is.
 */

/**
 * Carbon mass with the unit chosen by magnitude.
 *
 * A scheduler that has run for a week produces numbers spanning six orders of magnitude —
 * a single job saves grams, a month saves kilograms. Fixing the unit makes one end of that
 * range unreadable, so the unit follows the number.
 */
export function carbon(grams: number): string {
  const magnitude = Math.abs(grams)
  if (magnitude >= 1_000_000) return `${(grams / 1_000_000).toFixed(2)} tCO₂e`
  if (magnitude >= 1_000) return `${(grams / 1_000).toFixed(2)} kgCO₂e`
  return `${grams.toFixed(1)} gCO₂e`
}

/** Grid intensity. Always gCO₂/kWh — the range is narrow enough that switching units
 *  would obscure the comparison rather than help it. */
export function intensity(value: number): string {
  return `${Math.round(value)} gCO₂/kWh`
}

/** A duration in hours, read as a person would say it. */
export function hours(value: number): string {
  if (!Number.isFinite(value)) return '—'
  if (value < 1) return `${Math.round(value * 60)} min`
  const whole = Math.floor(value)
  const minutes = Math.round((value - whole) * 60)
  return minutes === 0 ? `${whole} h` : `${whole} h ${minutes} min`
}

/** A share as a percentage. Signed, because a negative saving is a real outcome and
 *  hiding its sign would be the one formatting choice that changes the meaning. */
export function share(value: number): string {
  return `${value >= 0 ? '' : '−'}${Math.abs(value * 100).toFixed(1)}%`
}

/** Local time, hour and minute. The API speaks UTC throughout; a dashboard read by a human
 *  in a room should not. */
export function clock(iso: string): string {
  return new Date(iso).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })
}

/** Date and time, for anything that may be more than a day away. */
export function stamp(iso: string): string {
  return new Date(iso).toLocaleString([], {
    month: 'short',
    day: 'numeric',
    hour: '2-digit',
    minute: '2-digit',
  })
}

/** Which band an intensity falls in. Drives the only three colours in the project that
 *  carry meaning rather than decoration. */
export function band(value: number): 'clean' | 'moderate' | 'dirty' {
  if (value < 150) return 'clean'
  if (value < 300) return 'moderate'
  return 'dirty'
}
