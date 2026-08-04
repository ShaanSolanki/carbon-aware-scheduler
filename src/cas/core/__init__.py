"""Cross-cutting concerns. Not a synopsis module — everything else depends on it.

Holds settings, structured logging, the error taxonomy, and time utilities.
Every datetime in this codebase passes through `core.timeutil`: timestamps are
UTC and timezone-aware without exception, and intervals are half-open
`[start, end)` so that emissions integration cannot double-count a boundary
(ARCHITECTURE §4).
"""
