"""Single source of truth for mapping stored graph labels to training classes."""

WHITE = "white"
ANOMALY = "anomaly"


def binary_label(raw_label, source=None):
    """Map a stored label to ``white`` or ``anomaly``.

    A missing or empty label is an error. Treating it as ``anomaly`` (as
    ``label != "white"`` does) would silently inject mislabeled graphs.
    """
    if raw_label is None or not str(raw_label).strip():
        where = f" in {source}" if source else ""
        raise ValueError(f"Graph label is missing{where}")
    return WHITE if str(raw_label).strip() == WHITE else ANOMALY
