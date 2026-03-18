from __future__ import annotations

from typing import Dict, List, Optional


def build_risk_proxy(mean_cost: float, direct_ratio: float, standard_ratio: float) -> float:
    """Approximate key-action risk from training statistics."""
    return float(mean_cost) * (1.0 + 0.5 * float(direct_ratio) + 0.2 * float(standard_ratio))


def summarize_recent_records(records: List[Dict[str, float]]) -> Dict[str, float]:
    if not records:
        raise ValueError("records must not be empty")

    keys = ("success_rate", "risk_proxy", "avg_steps", "mean_cost", "mean_rew")
    summary: Dict[str, float] = {
        "iter": float(records[-1]["iter"]),
        "window_size": float(len(records)),
    }
    for key in keys:
        summary[key] = sum(float(record[key]) for record in records) / len(records)
    return summary


def risk_success_floor(best_success_rate: float, margin: float = 0.10, minimum: float = 0.15) -> float:
    return max(minimum, best_success_rate - margin)


def should_update_best_success(
    candidate: Dict[str, float], best: Optional[Dict[str, float]]
) -> bool:
    if best is None:
        return True

    if candidate["success_rate"] > best["success_rate"] + 1e-9:
        return True
    if candidate["success_rate"] + 1e-9 < best["success_rate"]:
        return False

    if candidate["risk_proxy"] < best["risk_proxy"] - 1e-9:
        return True
    if candidate["risk_proxy"] > best["risk_proxy"] + 1e-9:
        return False

    return candidate["avg_steps"] < best["avg_steps"] - 1e-9


def should_update_best_risk(
    candidate: Dict[str, float],
    best: Optional[Dict[str, float]],
    success_floor: float,
) -> bool:
    if candidate["success_rate"] + 1e-9 < success_floor:
        return False
    if best is None:
        return True

    if candidate["risk_proxy"] < best["risk_proxy"] - 1e-9:
        return True
    if candidate["risk_proxy"] > best["risk_proxy"] + 1e-9:
        return False

    if candidate["success_rate"] > best["success_rate"] + 1e-9:
        return True
    if candidate["success_rate"] + 1e-9 < best["success_rate"]:
        return False

    return candidate["avg_steps"] < best["avg_steps"] - 1e-9
