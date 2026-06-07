from config import WEIGHTS, SCORE_LABELS


def get_label(score: float) -> tuple[str, str]:
    """Return (label_text, rich_color) for a given 0-100 score."""
    for threshold, label, color in SCORE_LABELS:
        if score >= threshold:
            return label, color
    return SCORE_LABELS[-1][1], SCORE_LABELS[-1][2]


def aggregate(tech: dict, fund: dict, eps: dict, val: dict) -> dict:
    """
    Combine four category result dicts into a final result.

    Each input dict must have a "score" key (float 0-100).
    Returns:
      {
        "final": float,
        "label": str,
        "color": str,
        "categories": {
          "technical":   {"score": float, "weight": float, "weighted": float, ...rest},
          "fundamental": {...},
          "eps":         {...},
          "valuation":   {...},
        }
      }
    """
    categories = {
        "technical":   tech,
        "fundamental": fund,
        "eps":         eps,
        "valuation":   val,
    }

    final = 0.0
    for key, result in categories.items():
        w = WEIGHTS[key]
        weighted = result["score"] * w
        result["weight"]   = w
        result["weighted"] = round(weighted, 2)
        final += weighted

    final = round(final, 1)
    label, color = get_label(final)

    return {
        "final":      final,
        "label":      label,
        "color":      color,
        "categories": categories,
    }
