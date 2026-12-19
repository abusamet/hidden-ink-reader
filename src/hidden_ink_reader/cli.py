# SPDX-License-Identifier: MIT
# Author: Abu Samet Ibna Haque
"""CLI: demo | read | replay | stream | evaluate | cost | astra."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .core import (DatasetBuilder, StreamingReader, evaluate, load_trajectory,
                   read_trajectory, replay_svg, synthesize)
from .openai_adapter import estimate_request_cost, read_with_astra


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="hidden-ink-reader",
                                description="Read handwriting from pen motion alone")
    sub = p.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("demo", help="synthesize + read a hidden message")
    d.add_argument("--text", default="HELLO")
    d.add_argument("--jitter", type=float, default=0.01)

    r = sub.add_parser("read", help="read trajectory JSON/CSV file")
    r.add_argument("file")
    r.add_argument("--charset", default="all", choices=["all", "en", "bn", "digits"])

    rp = sub.add_parser("replay", help="write animated SVG replay")
    rp.add_argument("--text", default="HELLO")
    rp.add_argument("--out", default="replay.svg")

    st = sub.add_parser("stream", help="real-time streaming demo")
    st.add_argument("--text", default="DHAKA")

    ev = sub.add_parser("evaluate", help="evaluate on synthesized dataset")
    ev.add_argument("--chars", default="ABCDEFGH0123456789")

    co = sub.add_parser("cost", help="estimate GPT-6.3 Astra cost")
    co.add_argument("--frames", type=int, default=12)

    a = sub.add_parser("astra", help="GPT-6.3 Astra read (consent + key required)")
    a.add_argument("--text", default="HELLO", help="synthesized trajectory to send")
    a.add_argument("--consent", action="store_true")
    a.add_argument("--dry-run", action="store_true")

    args = p.parse_args(argv)

    if args.cmd == "demo":
        samples = synthesize(args.text, jitter=args.jitter)
        reading = read_trajectory(samples)
        print(json.dumps(reading.to_dict(), ensure_ascii=False, indent=2))
    elif args.cmd == "read":
        reading = read_trajectory(Path(args.file).read_text(encoding="utf-8"),
                                  charset=args.charset)
        print(json.dumps(reading.to_dict(), ensure_ascii=False, indent=2))
    elif args.cmd == "replay":
        svg = replay_svg(synthesize(args.text), title=f"Hidden ink: {args.text}")
        Path(args.out).write_text(svg, encoding="utf-8")
        print(f"wrote {args.out} ({len(svg)} bytes)")
    elif args.cmd == "stream":
        reader = StreamingReader()
        for s in synthesize(args.text):
            result = reader.feed(s)
            if result:
                print(f"  char: {result.char} ({result.confidence:.2f})")
        last = reader.flush()
        if last:
            print(f"  char: {last.char} ({last.confidence:.2f})")
        print("streamed:", reader.text)
    elif args.cmd == "evaluate":
        ds = DatasetBuilder()
        for ch in args.chars:
            ds.add(ch, synthesize(ch, jitter=0.01, seed=hash(ch) % 997), consent=True)
        print(json.dumps(evaluate(ds), ensure_ascii=False, indent=2))
    elif args.cmd == "cost":
        print(json.dumps(estimate_request_cost(args.frames), indent=2))
    elif args.cmd == "astra":
        try:
            out = read_with_astra(synthesize(args.text), consent=args.consent,
                                  dry_run=args.dry_run)
        except Exception as exc:  # consent / missing key: honest CLI error
            print(f"error: {exc}", file=sys.stderr)
            return 2
        print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
