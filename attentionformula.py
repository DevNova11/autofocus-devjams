
# Attention scoring formula for driver monitoring system
# Compatible with driver_monitor_stable.py and phone detection
# Install required modules: numpy


# Improved attention scoring formula for driver monitoring system
# Uses weighted, nonlinear combination of metrics for live scoring
import math
from dataclasses import dataclass
from typing import Tuple, Dict, Any


@dataclass
class DriverMetrics:
	stable_ear: float
	iris_deviation: float
	stable_yaw: float
	stable_pitch: float
	mouth_activity: float = 0.0
	phone_usage: float = 0.0
	blink_freq_dev: float = 0.0


DEFAULT_WEIGHTS: Dict[str, float] = {
	"e": 0.25,  # eye off-road (iris deviation)
	"b": 0.10,  # blink / EAR
	"f": 0.05,  # blink frequency deviation
	"h": 0.15,  # head pose
	"m": 0.20,  # mouth activity (yawn / talking)
	"p": 0.25,  # phone usage
}


def _sigmoid(x: float, T: float, rho: float = 20.0) -> float:
	"""Smooth step used for penalty terms.

	Values close to 0 when x << T and approach 1 when x >> T.
	"""
	return 1.0 / (1.0 + math.exp(-rho * (x - T)))


def compute_distraction_from_metrics(
	metrics: DriverMetrics,
	weights: Dict[str, float] = DEFAULT_WEIGHTS,
	return_breakdown: bool = False,
) -> Tuple[float, int]:
	"""Compute distraction intensity (DI) and a gamified score from driver metrics.

	Contract / shape:
	- Input: DriverMetrics with fields in expected ranges (some clamping applied).
	- Output: (DI, Score) where DI is in [0, 1] and Score is int in [0, 100].

	Notes:
	- Keeps the original algorithm and numeric behavior while improving clarity,
	  adding type hints, input validation and an optional detailed breakdown.
	"""

	# Validate & clamp inputs into expected ranges
	e = float(metrics.iris_deviation)
	ear = float(metrics.stable_ear)
	yaw = float(metrics.stable_yaw)
	pitch = float(metrics.stable_pitch)
	m = float(metrics.mouth_activity)
	p = float(metrics.phone_usage)
	f = float(metrics.blink_freq_dev)

	# Normalizations (match prior numeric behavior)
	e = min(1.0, max(0.0, e / 0.35))
	b = min(1.0, max(0.0, (0.25 - ear) / 0.25))
	f = min(1.0, max(0.0, f))
	h = min(1.0, max(0.0, max(abs(yaw) / 45.0, abs(pitch) / 30.0)))
	m = min(1.0, max(0.0, m))
	p = min(1.0, max(0.0, p))

	# Weighted linear combination
	L = (
		weights.get("e", 0.0) * e
		+ weights.get("b", 0.0) * b
		+ weights.get("f", 0.0) * f
		+ weights.get("h", 0.0) * h
		+ weights.get("m", 0.0) * m
		+ weights.get("p", 0.0) * p
	)

	# Nonlinear amplifier (keeps same constant)
	A = 1.0 - math.exp(-2.5 * L)

	# Penalty composition
	P = 1.0
	P += 0.25 * _sigmoid(e, 0.5)   # eyes off-road
	P += 0.18 * _sigmoid(b, 0.7)   # long blinks / EAR
	P += 0.12 * _sigmoid(h, 0.6)   # head pose
	P += 0.30 * _sigmoid(p, 0.5)   # phone usage

	# Interaction penalty (phone + eye-off-road)
	I = 1.0 + 0.4 * (_sigmoid(e, 0.5) * p)

	DI = min(1.0, A * P * I)
	Score = int(round(100.0 * (1.0 - DI ** 1.5)))

	if return_breakdown:
		breakdown: Dict[str, Any] = {
			"normalized": {"e": e, "b": b, "f": f, "h": h, "m": m, "p": p},
			"L": L,
			"A": A,
			"P": P,
			"I": I,
			"DI": DI,
			"Score": Score,
		}
		return DI, Score, breakdown  # type: ignore[return-value]

	return DI, Score

if __name__ == "__main__":
	# New set of 6 diverse test cases
	test_cases = [
		DriverMetrics(0.28, 0.05, 0, 0, 0, 0, 0),      # 1. Fully attentive
		DriverMetrics(0.20, 0.40, 20, 10, 1, 1, 0.5),  # 2. Very distracted, phone, yawning
		DriverMetrics(0.25, 0.35, 0, 0, 0, 1, 0),      # 3. Phone only
		DriverMetrics(0.22, 0.10, 30, 0, 0, 0, 0),     # 4. Head turned, otherwise attentive
		DriverMetrics(0.18, 0.50, 0, 0, 0, 0, 0.8),    # 5. Drowsy, eyes off-road, abnormal blinking
		DriverMetrics(0.26, 0.15, 5, 5, 0.5, 0, 0.2),  # 6. Mild distraction, talking
	]

	# Print a compact table
	print("| Case | ear  | iris | yaw | pit | mouth | phone | blink | DI   | Score |")
	print("|------|------|------|-----|-----|-------|-------|-------|------|-------|")
	for i, m in enumerate(test_cases, 1):
		DI, score = compute_distraction_from_metrics(m)
		print(
			f"| {i:<4} | {m.stable_ear:.2f} | {m.iris_deviation:.2f} |"
			f" {int(m.stable_yaw):3d} | {int(m.stable_pitch):3d} | {m.mouth_activity:.1f}   | {m.phone_usage:.1f}   | {m.blink_freq_dev:.1f}   | {DI:.3f} | {score:3d}   |"
		)
