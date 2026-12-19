"""Demo: synthesize a hidden message, read it back, write an SVG replay."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hidden_ink_reader import read_trajectory, replay_svg, synthesize

samples = synthesize("HELLO DHAKA", jitter=0.01)
reading = read_trajectory(samples)          # trajectory only — no ink image
print("hidden message:", reading.text, "| confidence:", reading.mean_confidence)
Path("replay.svg").write_text(replay_svg(samples, title="Hidden ink: HELLO DHAKA"))
print("wrote replay.svg")
