# Research notes

## Online vs offline handwriting recognition
Offline recognition reads a finished ink image. **Online** recognition reads
the time-ordered pen-tip coordinate signal itself — which is exactly the
"hidden message" case: the ink may be invisible, but the motion is the data.
Accelerometer-pen studies show DTW template matching over motion signals
reaching ~85–91% on digits (user-independent / user-dependent), which
motivates this repo's DTW core for small, consented character sets.

- Online handwriting trajectory reconstruction from kinematic sensors (TCN +
  DTW alignment): https://arxiv.org/html/2607.26733
- Accelerometer-based pen + DTW digit recognition:
  https://www.atlantis-press.com/article/6908.pdf
- Trajectory recovery from offline images (diffusion, DTW metrics):
  https://arxiv.org/html/2607.03422

## Why trajectory + vision model
A trajectory alone loses pen-lift/pressure certainty; video frames alone lose
precise timing. GPT-6.3 Astra (released 11 Dec 2026, API id `gpt-6.3-astra`)
added native audio/video understanding via the Responses API at $8 input /
$40 output per 1M tokens (standard tier, cached input $0.40; long-context
above 272K input tokens $16/$60). The adapter therefore sends BOTH sampled
frames and a compact numeric trajectory summary, and asks for JSON with
per-character confidence. Verify model availability and pricing on your own
account before use.

- https://www.edenai.co/post/gpt-6-3-astra-api-same-price
- https://thekernelbrief.com/blog/gpt-6-3-astra-whats-new-benchmarks-pricing

## Gap this repo fills
Existing online-handwriting toolkits assume a tablet/digital pen and a
trained neural model. There was no zero-dependency, offline, Bangla+English
trajectory reader with a consent-gated vision-model fallback. That is this
repo: stdlib Python, canonical templates + user-trained samples, honest
confidence/unknown handling.

## Honest limits
Template DTW suits printed/clear letters and small phrase sets, not cursive
free writing. Bangla support is digits + a letter subset (no conjuncts /
matra joining yet). Camera landmark noise directly hurts accuracy — smooth,
keep the pen tip visible, and prefer the Astra adapter for messy motion.
