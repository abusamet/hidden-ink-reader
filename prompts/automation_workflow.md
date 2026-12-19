# Automation workflow — camera to hidden message

1. Track the pen tip (e.g. MediaPipe hand landmarks, index fingertip) and
   export `[{t, x, y, pressure?, down?}]` JSON or CSV.
2. Local read: `hidden-ink-reader read trajectory.json`
3. If mean confidence < 0.55 and the writer consents, estimate Astra cost:
   `hidden-ink-reader cost --frames 12`, then run the adapter with frames.
4. Show the animated replay (`hidden-ink-reader replay`) so the writer can
   verify what was read.
5. Log only the final text + confidence, not the raw trajectory, unless the
   writer opted into the dataset builder.
