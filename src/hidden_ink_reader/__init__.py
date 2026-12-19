# SPDX-License-Identifier: MIT
"""Hidden Ink Reader — handwriting from pen motion alone. Author: Abu Samet Ibna Haque."""
from .core import (DatasetBuilder, Reading, Sample, StreamingReader, Stroke,
                   TemplateBank, evaluate, load_trajectory, read_trajectory,
                   recognize_character, replay_svg, segment_strokes, synthesize)
from .openai_adapter import estimate_cost, read_with_astra

__version__ = "0.1.0"
__all__ = ["DatasetBuilder", "Reading", "Sample", "StreamingReader", "Stroke",
           "TemplateBank", "evaluate", "load_trajectory", "read_trajectory",
           "recognize_character", "replay_svg", "segment_strokes", "synthesize",
           "estimate_cost", "read_with_astra", "__version__"]
