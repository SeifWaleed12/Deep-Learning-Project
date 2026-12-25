"""Label definitions for the 12-class Speech Commands task (same as Papers 1-3)."""

SILENCE = "silence"
UNKNOWN = "unknown"
KEYWORDS = ["yes", "no", "up", "down", "left", "right", "on", "off", "stop", "go"]

# Index order is fixed: 0=silence, 1=unknown, 2..11 = keywords
CLASSES = [SILENCE, UNKNOWN] + KEYWORDS
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}
NUM_CLASSES = len(CLASSES)  # 12
