"""M3 Job Queue & Admission, M4 Optimisation Engine, M5 Deadline Safety Guard.

The scheduler is an **admission and deferral layer**: it decides only *when* a
job is released. Placement stays with the cluster scheduler, which keeps the
integration surface small.

* **M3 admission** rejects infeasible jobs up front (deadline earlier than
  duration) rather than queueing something that can never succeed.
* **M4 optimisation** is a CP-SAT model minimising forecast emissions subject to
  deadline and per-slot capacity constraints, re-solved on a rolling tick. A
  solver timeout returns the best feasible solution found, never nothing.
* **M5 the Safety Guard** runs on its own faster tick, entirely outside the
  optimiser, and force-dispatches any job that has reached its latest safe
  start. This is what makes the zero-violation claim structural rather than a
  statement about forecast accuracy — see ARCHITECTURE §7.

The guard must never be weakened to obtain a carbon saving.
"""
