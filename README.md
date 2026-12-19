<p align="center"><img src="assets/banner.svg" alt="Hidden Ink Reader" width="100%"></p>

<h1 align="center">Hidden Ink Reader</h1>
<p align="center"><b>Read the message from the pen's motion — even when the ink is invisible.</b></p>

<p align="center">
<img src="https://img.shields.io/badge/license-MIT-C9A227" alt="MIT">
<img src="https://img.shields.io/badge/version-0.1.0-0A1F44" alt="v0.1.0">
<img src="https://img.shields.io/badge/python-3.11%2B-0A1F44" alt="Python">
<img src="https://img.shields.io/badge/dependencies-zero-C9A227" alt="Zero dependencies">
<img src="https://img.shields.io/badge/tests-57%20passing-0A1F44" alt="57 tests">
<img src="https://img.shields.io/badge/PRs-welcome-C9A227" alt="PRs welcome">
</p>

Someone writes on camera with a pen — but there is no visible ink, or the
paper is blank, or only the hand motion can be seen. **Hidden Ink Reader**
turns the pen-tip trajectory into text: stroke segmentation, smoothing,
DTW letter recognition (English A–Z, digits, Bangla digits + letter subset),
word assembly with dictionary correction, confidence scores with honest
`?` for unknown characters, an animated SVG replay of the writing, and an
optional **GPT-6.3 Astra** adapter that reads frames + trajectory together.

By **Abu Samet Ibna Haque**. Zero dependencies, stdlib Python only.

## Why this exists

Vision models can now watch handwriting motion, but they cost money per call
and need your video uploaded. A local trajectory engine is free, private,
and instant for clear writing — and it knows when it is unsure. This repo
combines both: local first, Astra only with consent and a cost estimate.

## Features

- 📥 **Flexible input** — trajectory JSON/CSV, `[x,y]`/`[t,x,y]` tuples,
  nested pen-tip landmark dicts (MediaPipe-style)
- ✂️ **Stroke segmentation** — pen down/up from explicit flag, pressure,
  z-height, time gaps, or teleport jumps (hidden-message mode)
- 🧹 **Smoothing + normalization** — moving average, arc-length resampling,
  aspect-preserving unit-box scaling
- 🔤 **DTW recognition** — canonical templates for EN A–Z, 0–9, Bangla
  ০–৯ and a Bangla letter subset; train your own samples into the bank
- 📖 **Word assembly** — character/word grouping by spacing, dictionary
  correction (`HELO → HELLO`), alternatives per character
- ❓ **Confidence + unknown** — low-margin characters become `?`, never a
  silent guess
- 🎬 **Animated replay** — navy/gold SVG that redraws the writing stroke by
  stroke
- ⚡ **Real-time streaming** — feed samples one by one, characters emit as
  the pen lifts
- 🗂️ **Dataset builder + evaluation** — consent-gated JSONL collection,
  accuracy/confusion report, template-bank training
- 🤖 **GPT-6.3 Astra adapter** — `gpt-6.3-astra` via Responses API, frames +
  trajectory summary, consent gate, dry-run, mock transport for tests,
  cost estimator ($8/$40 per 1M tokens standard tier)

## Architecture

<p align="center"><img src="assets/architecture.svg" alt="Architecture" width="100%"></p>

## Quick start

Not on PyPI — install from GitHub:

```bash
git clone https://github.com/abusamet/hidden-ink-reader.git
cd hidden-ink-reader
PYTHONPATH=src python3 -m hidden_ink_reader demo --text HELLO
PYTHONPATH=src python3 -m hidden_ink_reader stream --text DHAKA
PYTHONPATH=src python3 -m hidden_ink_reader replay --text HELLO --out replay.svg
python3 examples/demo.py
```

Library use:

```python
from hidden_ink_reader import read_trajectory, synthesize

samples = synthesize("TRUE NORTH", jitter=0.01)   # or load your JSON/CSV
reading = read_trajectory(samples)                # trajectory only, no ink
print(reading.text, reading.mean_confidence)      # TRUE NORTH 0.8...
```

Your own trajectory file (`trajectory.json`):

```json
[{"t": 0.00, "x": 0.10, "y": 0.90, "down": true},
 {"t": 0.03, "x": 0.30, "y": 0.10, "down": true}]
```

```bash
PYTHONPATH=src python3 -m hidden_ink_reader read trajectory.json --charset en
```

## GPT-6.3 Astra mode (optional)

```bash
export OPENAI_API_KEY=...        # your key, never hardcode it
PYTHONPATH=src python3 -m hidden_ink_reader cost --frames 12
PYTHONPATH=src python3 -m hidden_ink_reader astra --consent --dry-run
```

```python
from hidden_ink_reader import read_with_astra
result = read_with_astra(samples, frames=["frame1.jpg", "frame2.jpg"],
                         consent=True)   # nothing is sent without consent
print(result["text"], result["confidence"], result["cost"])
```

Verify model availability and pricing on your OpenAI account; rates change.

## Privacy

Handwriting and video are personal. This toolkit is local-first: the DTW
engine never touches the network, the dataset builder refuses samples
without `consent=True`, and the Astra adapter refuses to send anything
without explicit consent. Only read writing from people who agreed to it.

## Honest limitations

- Template DTW suits clear, printed-style letters and small phrase sets —
  not cursive free writing or signatures.
- Bangla support is digits + a letter subset; conjuncts and matra joining
  are not modelled yet.
- Accuracy depends on landmark quality: keep the pen tip visible, write
  slowly, and lift the pen clearly between letters.
- The Astra adapter's reading is a model judgement, not ground truth —
  check its confidence and the replay before acting on a message.

## Prompts & automation

See [`prompts/system_agent.md`](prompts/system_agent.md) and
[`prompts/automation_workflow.md`](prompts/automation_workflow.md) for an
agent setup (camera → landmarks → local read → optional Astra escalation).
Research background: [`docs/research.md`](docs/research.md).

## Roadmap

- Cursive stroke-order features and a small trained sequence model
- Full Bangla alphabet with conjunct handling
- MediaPipe landmark capture helper script
- MCP server mode for agent use

## Contributing

PRs welcome — see [CONTRIBUTING.md](CONTRIBUTING.md). Tests:
`python3 -m unittest discover -s tests` (57 tests).

## License

MIT © 2026 Abu Samet Ibna Haque — see [LICENSE](LICENSE).
