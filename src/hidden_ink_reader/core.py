# SPDX-License-Identifier: MIT
# Author: Abu Samet Ibna Haque
"""Hidden Ink Reader core: trajectory -> strokes -> characters -> words.

Online handwriting recognition from pen-tip / hand landmark motion alone.
No ink image is required: the time-ordered (x, y) trajectory is the signal.
"""
from __future__ import annotations

import csv
import io
import json
import math
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Iterable, Sequence

Point = tuple[float, float]


@dataclass
class Sample:
    t: float
    x: float
    y: float
    pressure: float | None = None
    down: bool | None = None
    z: float | None = None

    def xy(self) -> Point:
        return (self.x, self.y)


@dataclass
class Stroke:
    samples: list[Sample] = field(default_factory=list)

    @property
    def points(self) -> list[Point]:
        return [s.xy() for s in self.samples]

    @property
    def duration(self) -> float:
        return self.samples[-1].t - self.samples[0].t if len(self.samples) > 1 else 0.0

    @property
    def length(self) -> float:
        return path_length(self.points)

    @property
    def bbox(self) -> tuple[float, float, float, float]:
        xs = [s.x for s in self.samples]; ys = [s.y for s in self.samples]
        return (min(xs), min(ys), max(xs), max(ys)) if xs else (0, 0, 0, 0)


# ---------------------------------------------------------------- loading
def load_trajectory(data) -> list[Sample]:
    """Accept list[dict], JSON text, CSV text, or a path. Flexible keys."""
    if isinstance(data, (str, Path)):
        text = Path(data).read_text(encoding="utf-8") if Path(str(data)).exists() else str(data)
        text = text.strip()
        if text.startswith("[") or text.startswith("{"):
            return load_trajectory(json.loads(text))
        return _load_csv(text)
    if isinstance(data, dict):
        for key in ("samples", "points", "trajectory", "landmarks"):
            if key in data:
                return load_trajectory(data[key])
        raise ValueError("dict input needs samples/points/trajectory key")
    out: list[Sample] = []
    for i, row in enumerate(data):
        if isinstance(row, Sample):
            out.append(row); continue
        if isinstance(row, (list, tuple)):
            # [x, y] or [t, x, y] or [t, x, y, pressure]
            if len(row) == 2:
                out.append(Sample(float(i), float(row[0]), float(row[1])))
            elif len(row) >= 3:
                out.append(Sample(float(row[0]), float(row[1]), float(row[2]),
                                  float(row[3]) if len(row) > 3 else None))
            continue
        if isinstance(row, dict):
            # landmark dicts: pen tip may be nested
            src = row.get("pen_tip") or row.get("tip") or row.get("index_tip") or row
            x = src.get("x"); y = src.get("y")
            if x is None or y is None:
                continue
            down = row.get("down", row.get("pen_down", row.get("touching")))
            out.append(Sample(
                t=float(row.get("t", row.get("time", row.get("timestamp", i)))),
                x=float(x), y=float(y),
                pressure=_f(row.get("pressure", row.get("force"))),
                down=None if down is None else bool(down),
                z=_f(src.get("z", row.get("z"))),
            ))
    out.sort(key=lambda s: s.t)
    return out


def _f(v):
    return None if v is None else float(v)


def _load_csv(text: str) -> list[Sample]:
    rows = list(csv.DictReader(io.StringIO(text)))
    if not rows:
        return []
    out = []
    for i, r in enumerate(rows):
        r = {(k or "").strip().lower(): v for k, v in r.items()}
        if "x" not in r or "y" not in r:
            raise ValueError("CSV needs x,y columns")
        down = r.get("down", r.get("pen_down"))
        out.append(Sample(
            t=float(r.get("t") or r.get("time") or i), x=float(r["x"]), y=float(r["y"]),
            pressure=_f(r.get("pressure") or None),
            down=None if down in (None, "") else str(down).lower() in ("1", "true", "yes", "down"),
            z=_f(r.get("z") or None)))
    out.sort(key=lambda s: s.t)
    return out


# ---------------------------------------------------------------- geometry
def path_length(points: Sequence[Point]) -> float:
    return sum(math.dist(points[i], points[i + 1]) for i in range(len(points) - 1))


def velocities(samples: Sequence[Sample]) -> list[float]:
    out = [0.0]
    for a, b in zip(samples, samples[1:]):
        dt = max(b.t - a.t, 1e-9)
        out.append(math.dist(a.xy(), b.xy()) / dt)
    return out


def smooth(samples: Sequence[Sample], window: int = 3) -> list[Sample]:
    """Moving-average smoothing; keeps t/pressure/down of centre sample."""
    if window < 2 or len(samples) < 3:
        return list(samples)
    half = window // 2
    out = []
    for i, s in enumerate(samples):
        lo, hi = max(0, i - half), min(len(samples), i + half + 1)
        chunk = [c for c in samples[lo:hi] if c.down == s.down] or [s]
        out.append(Sample(s.t, sum(c.x for c in chunk) / len(chunk),
                          sum(c.y for c in chunk) / len(chunk),
                          s.pressure, s.down, s.z))
    return out


def resample(points: Sequence[Point], n: int = 32) -> list[Point]:
    if not points:
        return []
    if len(points) == 1 or path_length(points) == 0:
        return [points[0]] * n
    total = path_length(points)
    step = total / (n - 1)
    out = [points[0]]
    acc = 0.0
    prev = points[0]
    for p in points[1:]:
        d = math.dist(prev, p)
        while acc + d >= step and len(out) < n - 1:
            ratio = (step - acc) / d if d else 0
            prev = (prev[0] + ratio * (p[0] - prev[0]), prev[1] + ratio * (p[1] - prev[1]))
            out.append(prev)
            d = math.dist(prev, p)
            acc = 0.0
        acc += d
        prev = p
    while len(out) < n:
        out.append(points[-1])
    return out[:n]


def normalize(points: Sequence[Point], n: int = 32) -> list[Point]:
    """Resample + translate/scale into unit box, preserving aspect ratio."""
    pts = resample(points, n)
    if not pts:
        return pts
    xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
    w, h = max(xs) - min(xs), max(ys) - min(ys)
    scale = max(w, h) or 1.0
    cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
    return [((x - cx) / scale + 0.5, (y - cy) / scale + 0.5) for x, y in pts]


def dtw(a: Sequence[Point], b: Sequence[Point]) -> float:
    """Dynamic time warping distance, normalised by path length."""
    if not a or not b:
        return float("inf")
    prev = [float("inf")] * (len(b) + 1)
    prev[0] = 0.0
    for i in range(1, len(a) + 1):
        cur = [float("inf")] * (len(b) + 1)
        for j in range(1, len(b) + 1):
            cost = math.dist(a[i - 1], b[j - 1])
            cur[j] = cost + min(prev[j], cur[j - 1], prev[j - 1])
        prev = cur
    return prev[len(b)] / (len(a) + len(b))


# ---------------------------------------------------------------- segmentation
def infer_down(samples: Sequence[Sample], pressure_threshold: float = 0.15,
               z_threshold: float | None = None) -> list[bool]:
    """Pen-down inference: explicit flag > pressure > z-height > all-down."""
    out = []
    for s in samples:
        if s.down is not None:
            out.append(s.down)
        elif s.pressure is not None:
            out.append(s.pressure >= pressure_threshold)
        elif s.z is not None and z_threshold is not None:
            out.append(s.z <= z_threshold)
        else:
            out.append(True)
    return out


def segment_strokes(samples: Sequence[Sample], *, min_points: int = 2,
                    gap_seconds: float = 0.45, jump_factor: float = 6.0) -> list[Stroke]:
    """Split into strokes on pen-up, long time gaps, or teleport jumps.

    Hidden-message mode: even with no pressure/down signal, a fast long
    repositioning jump between letters is treated as a pen lift.
    """
    if not samples:
        return []
    downs = infer_down(samples)
    speeds = velocities(samples)
    moving = sorted(v for v in speeds if v > 0)
    median_speed = moving[len(moving) // 2] if moving else 0.0
    strokes: list[Stroke] = []
    current: list[Sample] = []
    for i, s in enumerate(samples):
        if not downs[i]:
            if len(current) >= min_points:
                strokes.append(Stroke(current))
            current = []
            continue
        if current:
            prev = current[-1]
            gap = s.t - prev.t
            jump = math.dist(prev.xy(), s.xy())
            teleport = median_speed > 0 and speeds[i] > jump_factor * median_speed and gap > 0.08
            if gap > gap_seconds or teleport:
                if len(current) >= min_points:
                    strokes.append(Stroke(current))
                current = []
        current.append(s)
    if len(current) >= min_points:
        strokes.append(Stroke(current))
    return strokes


def group_characters(strokes: Sequence[Stroke], *, x_gap_ratio: float = 0.18) -> list[list[Stroke]]:
    """Group strokes into characters by horizontal proximity (multi-stroke letters)."""
    if not strokes:
        return []
    ordered = sorted(strokes, key=lambda s: s.bbox[0])
    heights = [max(s.bbox[3] - s.bbox[1], 1e-9) for s in ordered]
    typical = sorted(heights)[len(heights) // 2]
    groups: list[list[Stroke]] = [[ordered[0]]]
    for stroke in ordered[1:]:
        prev_right = max(s.bbox[2] for s in groups[-1])
        if stroke.bbox[0] - prev_right > x_gap_ratio * typical:
            groups.append([stroke])
        else:
            groups[-1].append(stroke)
    return groups


def group_words(char_groups: Sequence[Sequence[Stroke]], *, word_gap_ratio: float = 0.8) -> list[list[list[Stroke]]]:
    if not char_groups:
        return []
    def bounds(g):
        return (min(s.bbox[0] for s in g), max(s.bbox[2] for s in g),
                max(s.bbox[3] - s.bbox[1] for s in g))
    words = [[char_groups[0]]]
    for g in char_groups[1:]:
        prev = bounds(words[-1][-1]); cur = bounds(g)
        if cur[0] - prev[1] > word_gap_ratio * max(prev[2], cur[2], 1e-9):
            words.append([g])
        else:
            words[-1].append(g)
    return words


def character_points(group: Sequence[Stroke]) -> list[Point]:
    pts: list[Point] = []
    for stroke in group:
        pts.extend(stroke.points)
    return pts


# ---------------------------------------------------------------- templates
def _poly(spec: str) -> list[Point]:
    return [(float(a), float(b)) for a, b in (p.split(",") for p in spec.split())]


# Hand-authored canonical stroke paths in a 0..1 box (y down). Original data.
_TEMPLATES: dict[str, list[Point]] = {
    # digits
    "0": _poly(".5,0 .85,.1 1,.5 .85,.9 .5,1 .15,.9 0,.5 .15,.1 .5,0"),
    "1": _poly(".3,.25 .55,0 .55,1"),
    "2": _poly(".15,.25 .4,0 .8,.05 .9,.35 .1,1 .95,1"),
    "3": _poly(".15,.1 .75,0 .85,.3 .5,.48 .85,.6 .8,.92 .15,1"),
    "4": _poly(".65,1 .65,0 .05,.72 1,.72"),
    "5": _poly(".9,0 .2,0 .15,.45 .7,.42 .9,.65 .75,.95 .15,1"),
    "6": _poly(".85,.1 .35,.35 .12,.75 .3,1 .75,.98 .92,.7 .7,.48 .2,.55"),
    "7": _poly(".05,0 .95,0 .4,1"),
    "8": _poly(".5,.48 .2,.25 .3,0 .7,0 .85,.25 .5,.48 .15,.7 .3,1 .72,1 .9,.7 .5,.48"),
    "9": _poly(".15,.9 .65,.65 .88,.25 .7,0 .25,.02 .08,.3 .3,.52 .8,.45"),
    # uppercase letters (subset with distinctive single-path shapes + common)
    "A": _poly("0,1 .5,0 1,1 .78,.62 .22,.62"),
    "B": _poly(".15,1 .15,0 .65,.05 .82,.25 .6,.48 .15,.5 .68,.52 .88,.75 .65,.98 .15,1"),
    "C": _poly(".9,.15 .5,0 .12,.3 .12,.72 .5,1 .9,.85"),
    "D": _poly(".15,1 .15,0 .55,.05 .92,.5 .55,.95 .15,1"),
    "E": _poly(".9,0 .15,0 .15,.5 .75,.5 .15,.5 .15,1 .92,1"),
    "F": _poly(".9,0 .15,0 .15,.5 .72,.5 .15,.5 .15,1"),
    "G": _poly(".9,.2 .5,0 .1,.35 .15,.8 .55,1 .95,.85 .95,.55 .6,.55"),
    "H": _poly(".1,0 .1,1 .1,.5 .9,.5 .9,0 .9,1"),
    "I": _poly(".2,0 .8,0 .5,0 .5,1 .2,1 .8,1"),
    "J": _poly(".85,0 .85,.8 .55,1 .15,.85"),
    "K": _poly(".15,0 .15,1 .15,.52 .9,0 .45,.45 .95,1"),
    "L": _poly(".15,0 .15,1 .92,1"),
    "M": _poly(".05,1 .05,0 .5,.55 .95,0 .95,1"),
    "N": _poly(".08,1 .08,0 .92,1 .92,0"),
    "O": _poly(".5,0 .9,.12 1,.5 .9,.88 .5,1 .1,.88 0,.5 .1,.12 .5,0"),
    "P": _poly(".15,1 .15,0 .7,.05 .9,.28 .68,.52 .15,.52"),
    "Q": _poly(".5,0 .9,.12 1,.5 .88,.85 .55,.95 .95,1 .6,.78 .1,.88 0,.5 .1,.12 .5,0"),
    "R": _poly(".15,1 .15,0 .7,.05 .9,.28 .68,.52 .15,.52 .55,.55 .95,1"),
    "S": _poly(".88,.15 .5,0 .15,.2 .2,.45 .8,.58 .85,.82 .5,1 .12,.85"),
    "T": _poly(".05,0 .95,0 .5,0 .5,1"),
    "U": _poly(".1,0 .12,.8 .5,1 .88,.8 .9,0"),
    "V": _poly(".05,0 .5,1 .95,0"),
    "W": _poly(".02,0 .22,1 .5,.35 .78,1 .98,0"),
    "X": _poly(".05,0 .95,1 .5,.5 .95,0 .05,1"),
    "Y": _poly(".05,0 .5,.45 .95,0 .5,.45 .5,1"),
    "Z": _poly(".08,0 .92,0 .08,1 .92,1"),
    # Bangla digits (canonical simplified paths)
    "০": _poly(".5,.08 .88,.2 .95,.55 .7,.92 .3,.92 .05,.55 .12,.2 .5,.08"),
    "১": _poly(".25,.3 .6,.05 .6,.55 .6,1 .25,1 .95,1"),
    "২": _poly(".15,.3 .45,.05 .85,.15 .8,.45 .15,.95 .9,.95"),
    "৩": _poly(".15,.15 .7,.05 .85,.3 .5,.45 .85,.55 .8,.9 .2,.98"),
    "৪": _poly(".7,1 .7,.1 .1,.65 .95,.65 .7,.65 .7,1"),
    "৫": _poly(".85,.08 .25,.08 .2,.4 .72,.38 .9,.62 .7,.95 .18,.98"),
    "৬": _poly(".8,.15 .35,.4 .15,.78 .35,1 .78,.95 .9,.68 .65,.48 .22,.58"),
    "৭": _poly(".08,.08 .92,.08 .45,1"),
    "৮": _poly(".5,.45 .22,.22 .35,.02 .68,.02 .82,.22 .5,.45 .18,.68 .32,.98 .7,.98 .88,.68 .5,.45"),
    "৯": _poly(".2,.88 .68,.62 .88,.28 .68,.05 .28,.08 .12,.32 .35,.52 .82,.45"),
    # Bangla letters subset (simplified canonical paths, matra line first)
    "অ": _poly("0,.12 1,.12 .55,.12 .5,.45 .2,.35 .12,.7 .4,.95 .75,.8 .95,.45 .8,.15"),
    "আ": _poly("0,.12 1,.12 .9,.12 .9,1 .55,.12 .5,.45 .2,.35 .12,.7 .4,.95 .75,.8 .8,.4"),
    "ক": _poly("0,.12 1,.12 .45,.12 .45,.55 .15,.4 .1,.75 .45,1 .8,.8 .85,.4 .6,.55 .45,.55 .45,1"),
    "খ": _poly("0,.12 1,.12 .3,.12 .25,.5 .55,.35 .85,.5 .8,.9 .4,1 .15,.7 .3,.45"),
    "গ": _poly("0,.12 1,.12 .75,.12 .7,.6 .4,.95 .12,.8 .15,.45 .5,.35 .75,.6"),
    "চ": _poly("0,.12 1,.12 .35,.12 .3,.55 .65,.4 .9,.6 .75,.95 .3,.95 .12,.65"),
    "ট": _poly("0,.12 1,.12 .5,.12 .48,.5 .2,.42 .15,.8 .5,1 .85,.8 .82,.45"),
    "ত": _poly("0,.12 1,.12 .6,.12 .55,.45 .25,.35 .18,.75 .55,.95 .88,.7 .8,.35"),
    "দ": _poly("0,.12 1,.12 .45,.12 .42,.6 .15,.5 .2,.9 .6,1 .9,.75 .85,.3"),
    "ন": _poly("0,.12 1,.12 .3,.12 .28,.9 .6,.95 .88,.7 .85,.12"),
    "প": _poly("0,.12 1,.12 .25,.12 .22,.6 .55,.45 .88,.6 .82,1 .25,1 .22,.6"),
    "ব": _poly("0,.12 1,.12 .4,.12 .35,.5 .7,.38 .9,.6 .75,.95 .3,.9 .15,.6 .4,.5"),
    "ম": _poly("0,.12 1,.12 .25,.12 .22,.85 .55,.95 .85,.7 .82,.12 .55,.45 .3,.7"),
    "র": _poly("0,.12 1,.12 .55,.12 .5,.5 .2,.6 .5,.95 .9,.85 .85,.4"),
    "ল": _poly("0,.12 1,.12 .45,.12 .4,.55 .15,.7 .45,1 .85,.8 .8,.35"),
    "স": _poly("0,.12 1,.12 .35,.12 .3,.45 .7,.35 .9,.55 .8,.92 .35,.98 .15,.7"),
    "হ": _poly("0,.12 1,.12 .4,.12 .38,.55 .68,.42 .9,.6 .8,1 .35,.95 .18,.65"),
}

ENGLISH_CHARS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
BANGLA_CHARS = "০১২৩৪৫৬৭৮৯অআকখগচটতদনপবমরলসহ"


class TemplateBank:
    """Canonical templates + user-trained samples (dataset builder output)."""

    def __init__(self, charset: str = "all"):
        if charset == "en":
            keys = ENGLISH_CHARS
        elif charset == "bn":
            keys = BANGLA_CHARS
        elif charset == "digits":
            keys = "0123456789০১২৩৪৫৬৭৮৯"
        else:
            keys = ENGLISH_CHARS + BANGLA_CHARS
        self.templates: dict[str, list[list[Point]]] = {
            k: [normalize(_TEMPLATES[k])] for k in keys if k in _TEMPLATES}

    def add_sample(self, label: str, points: Sequence[Point]) -> None:
        self.templates.setdefault(label, []).append(normalize(points))

    def labels(self) -> list[str]:
        return sorted(self.templates)

    def to_json(self) -> str:
        return json.dumps({k: [[[round(x, 4), round(y, 4)] for x, y in t] for t in v]
                           for k, v in self.templates.items()}, ensure_ascii=False)

    @classmethod
    def from_json(cls, text: str) -> "TemplateBank":
        bank = cls.__new__(cls)
        raw = json.loads(text)
        bank.templates = {k: [[(float(x), float(y)) for x, y in t] for t in v]
                          for k, v in raw.items()}
        return bank


@dataclass
class CharResult:
    char: str
    confidence: float
    distance: float
    alternatives: list[tuple[str, float]] = field(default_factory=list)
    unknown: bool = False


def recognize_character(points: Sequence[Point], bank: TemplateBank | None = None,
                        *, unknown_threshold: float = 0.16) -> CharResult:
    bank = bank or TemplateBank()
    norm = normalize(points)
    scored = []
    for label, templates in bank.templates.items():
        best = min(dtw(norm, t) for t in templates)
        scored.append((best, label))
    scored.sort()
    if not scored:
        return CharResult("?", 0.0, float("inf"), [], True)
    best_d, best = scored[0]
    second_d = scored[1][0] if len(scored) > 1 else best_d + 0.1
    margin = max(second_d - best_d, 0.0)
    confidence = round(max(0.0, min(1.0, math.exp(-6 * best_d) * (0.65 + min(margin * 3, 0.35)))), 4)
    unknown = best_d > unknown_threshold
    alts = [(label, round(math.exp(-6 * d), 4)) for d, label in scored[1:4]]
    return CharResult("?" if unknown else best, confidence, round(best_d, 4), alts, unknown)


# ---------------------------------------------------------------- dictionary
DEFAULT_DICTIONARY = {
    "HELLO", "WORLD", "BANGLADESH", "DHAKA", "TRUE", "NORTH", "DIGITAL",
    "THANK", "YOU", "YES", "NO", "OK", "START", "STOP", "HELP", "CODE",
    "OPEN", "CLOSE", "LOVE", "GOOD", "MORNING", "NIGHT", "NAME", "HOME",
    "বাংলা", "ঢাকা", "ভালো", "ধন্যবাদ",
}


def levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def correct_word(word: str, dictionary: Iterable[str] | None = None,
                 max_distance: int = 2) -> tuple[str, bool]:
    words = set(dictionary or DEFAULT_DICTIONARY)
    if word in words or len(word) < 3:
        return word, False
    best = min(words, key=lambda w: (levenshtein(word, w), w), default=None)
    if best and levenshtein(word, best) <= max_distance and abs(len(best) - len(word)) <= 1:
        return best, True
    return word, False


# ---------------------------------------------------------------- pipeline
@dataclass
class Reading:
    text: str
    raw_text: str
    characters: list[CharResult]
    strokes: int
    words: list[str]
    corrected: list[str]
    mean_confidence: float
    hidden_mode: bool

    def to_dict(self) -> dict:
        d = asdict(self)
        return d


def read_trajectory(data, *, bank: TemplateBank | None = None, charset: str = "all",
                    dictionary: Iterable[str] | None = None,
                    hidden_mode: bool = True, smooth_window: int = 3) -> Reading:
    """Full pipeline. hidden_mode=True: trajectory only, ink never required."""
    samples = load_trajectory(data)
    if smooth_window:
        samples = smooth(samples, smooth_window)
    strokes = segment_strokes(samples)
    chars_groups = group_characters(strokes)
    word_groups = group_words(chars_groups)
    bank = bank or TemplateBank(charset)
    results: list[CharResult] = []
    raw_words, words, corrected = [], [], []
    for wg in word_groups:
        letters = []
        for cg in wg:
            r = recognize_character(character_points(cg), bank)
            results.append(r)
            letters.append(r.char)
        raw = "".join(letters)
        fixed, changed = correct_word(raw, dictionary)
        raw_words.append(raw)
        words.append(fixed)
        if changed:
            corrected.append(f"{raw}->{fixed}")
    mean_conf = round(sum(r.confidence for r in results) / len(results), 4) if results else 0.0
    return Reading(" ".join(words), " ".join(raw_words), results, len(strokes),
                   words, corrected, mean_conf, hidden_mode)


def synthesize(text: str, *, char_w: float = 1.0, gap: float = 0.35,
               word_gap: float = 0.9, jitter: float = 0.0, seed: int = 7) -> list[Sample]:
    """Generate a fictional trajectory writing `text` (demo/tests/dataset)."""
    import random
    rng = random.Random(seed)
    samples: list[Sample] = []
    x_cursor = 0.0
    t = 0.0
    for ch in text.upper() if all(ord(c) < 128 for c in text) else text:
        if ch == " ":
            x_cursor += word_gap
            t += 0.4
            continue
        template = _TEMPLATES.get(ch)
        if template is None:
            x_cursor += char_w + gap
            continue
        for px, py in resample(template, 40):
            jx = rng.uniform(-jitter, jitter); jy = rng.uniform(-jitter, jitter)
            samples.append(Sample(round(t, 3), x_cursor + px * char_w + jx, py + jy,
                                 pressure=0.6, down=True))
            t += 0.03
        samples.append(Sample(round(t, 3), x_cursor + char_w, 0.0, pressure=0.0, down=False))
        t += 0.25
        x_cursor += char_w + gap
    return samples


# ---------------------------------------------------------------- replay SVG
def replay_svg(samples: Sequence[Sample], *, width: int = 900, height: int = 320,
               title: str = "Hidden Ink Replay", duration: float = 6.0) -> str:
    """Animated SVG replay of the writing motion (navy/gold)."""
    strokes = segment_strokes(list(samples))
    all_pts = [s.xy() for s in samples] or [(0, 0), (1, 1)]
    xs = [p[0] for p in all_pts]; ys = [p[1] for p in all_pts]
    minx, maxx, miny, maxy = min(xs), max(xs), min(ys), max(ys)
    sx = (width - 80) / max(maxx - minx, 1e-9)
    sy = (height - 110) / max(maxy - miny, 1e-9)
    scale = min(sx, sy)
    def map_pt(p: Point) -> Point:
        return (40 + (p[0] - minx) * scale, 70 + (p[1] - miny) * scale)
    paths = []
    total = max(len(strokes), 1)
    for i, stroke in enumerate(strokes):
        pts = [map_pt(p) for p in stroke.points]
        d = "M " + " L ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
        length = max(path_length(pts), 1.0)
        begin = duration * i / total
        dur = duration / total
        paths.append(
            f'<path d="{d}" fill="none" stroke="#C9A227" stroke-width="5" '
            f'stroke-linecap="round" stroke-linejoin="round" '
            f'stroke-dasharray="{length:.0f}" stroke-dashoffset="{length:.0f}">'
            f'<animate attributeName="stroke-dashoffset" from="{length:.0f}" to="0" '
            f'begin="{begin:.2f}s" dur="{dur:.2f}s" fill="freeze"/></path>')
    safe_title = title.replace("&", "&amp;").replace("<", "&lt;")
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
            f'viewBox="0 0 {width} {height}">'
            f'<rect width="{width}" height="{height}" rx="18" fill="#0A1F44"/>'
            f'<text x="40" y="42" font-family="sans-serif" font-size="24" '
            f'font-weight="bold" fill="#FFFFFF">{safe_title}</text>'
            f'<text x="40" y="{height - 18}" font-family="sans-serif" font-size="13" '
            f'fill="#C9A227">Trajectory only — no ink required · Hidden Ink Reader</text>'
            + "".join(paths) + "</svg>")


# ---------------------------------------------------------------- streaming
class StreamingReader:
    """Real-time: feed samples one by one; completed characters emit early."""

    def __init__(self, bank: TemplateBank | None = None, charset: str = "all",
                 idle_gap: float = 0.6):
        self.bank = bank or TemplateBank(charset)
        self.idle_gap = idle_gap
        self.buffer: list[Sample] = []
        self.emitted: list[CharResult] = []

    def feed(self, sample: Sample) -> CharResult | None:
        if self.buffer and sample.t - self.buffer[-1].t > self.idle_gap:
            result = self.flush()
            self.buffer = [sample]
            return result
        # pen lifted and next stroke starts clearly to the right = new character
        if (sample.down and self.buffer and self.buffer[-1].down is False
                and sample.x - max(b.x for b in self.buffer) > 0.18):
            result = self.flush()
            self.buffer = [sample]
            return result
        self.buffer.append(sample)
        return None

    def feed_many(self, samples: Iterable[Sample]) -> list[CharResult]:
        out = []
        for s in samples:
            r = self.feed(s)
            if r:
                out.append(r)
        return out

    def flush(self) -> CharResult | None:
        if not self.buffer:
            return None
        strokes = segment_strokes(self.buffer)
        self.buffer = []
        if not strokes:
            return None
        pts: list[Point] = []
        for st in strokes:
            pts.extend(st.points)
        result = recognize_character(pts, self.bank)
        self.emitted.append(result)
        return result

    @property
    def text(self) -> str:
        return "".join(r.char for r in self.emitted)


# ---------------------------------------------------------------- dataset/eval
class DatasetBuilder:
    """Consent-gated labelled trajectory collection."""

    def __init__(self):
        self.rows: list[dict] = []

    def add(self, label: str, samples: Sequence[Sample], *, consent: bool = False,
            writer: str = "anonymous") -> None:
        if not consent:
            raise PermissionError("consent=True required to store handwriting data")
        self.rows.append({"label": label, "writer": writer,
                          "samples": [asdict(s) for s in samples]})

    def to_jsonl(self) -> str:
        return "\n".join(json.dumps(r, ensure_ascii=False) for r in self.rows)

    @classmethod
    def from_jsonl(cls, text: str) -> "DatasetBuilder":
        ds = cls()
        ds.rows = [json.loads(line) for line in text.splitlines() if line.strip()]
        return ds

    def train_bank(self, charset: str = "all") -> TemplateBank:
        bank = TemplateBank(charset)
        for row in self.rows:
            samples = load_trajectory(row["samples"])
            strokes = segment_strokes(samples)
            pts: list[Point] = []
            for st in strokes:
                pts.extend(st.points)
            if pts:
                bank.add_sample(row["label"], pts)
        return bank


def evaluate(dataset: DatasetBuilder, bank: TemplateBank | None = None) -> dict:
    bank = bank or TemplateBank()
    correct = 0
    confusion: dict[str, dict[str, int]] = {}
    confidences = []
    for row in dataset.rows:
        samples = load_trajectory(row["samples"])
        strokes = segment_strokes(samples)
        pts: list[Point] = []
        for st in strokes:
            pts.extend(st.points)
        r = recognize_character(pts, bank)
        confidences.append(r.confidence)
        confusion.setdefault(row["label"], {}).setdefault(r.char, 0)
        confusion[row["label"]][r.char] += 1
        correct += int(r.char == row["label"])
    total = len(dataset.rows)
    return {"total": total, "correct": correct,
            "accuracy": round(correct / total, 4) if total else 0.0,
            "mean_confidence": round(sum(confidences) / total, 4) if total else 0.0,
            "confusion": confusion}


def trajectory_summary(samples: Sequence[Sample]) -> dict:
    """Compact numeric summary sent (optionally) to a vision model."""
    strokes = segment_strokes(list(samples))
    speeds = velocities(samples)
    return {
        "samples": len(samples), "strokes": len(strokes),
        "duration_s": round(samples[-1].t - samples[0].t, 3) if len(samples) > 1 else 0,
        "path_length": round(sum(s.length for s in strokes), 3),
        "mean_speed": round(sum(speeds) / len(speeds), 3) if speeds else 0,
        "stroke_bboxes": [[round(v, 3) for v in s.bbox] for s in strokes],
        "downsampled_points": [[round(x, 3), round(y, 3)]
                               for x, y in resample([s.xy() for s in samples], 120)],
    }
