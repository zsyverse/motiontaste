"""Allow historical commands run from this report directory to find video_pipeline."""

import sys
from pathlib import Path

PIPELINE = Path(__file__).resolve().parents[2]
if str(PIPELINE) not in sys.path:
    sys.path.insert(0, str(PIPELINE))
