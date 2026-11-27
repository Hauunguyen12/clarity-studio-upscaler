from pathlib import Path
import cv2
import numpy as np


def _sample_frames(video_path: Path, num_samples: int = 6) -> list[np.ndarray]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return []
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    if total <= 0:
        cap.release()
        return []

    indices = np.linspace(0, max(0, total - 1), min(num_samples, total), dtype=int)
    frames: list[np.ndarray] = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, frame = cap.read()
        if ok and frame is not None:
            frames.append(frame)
    cap.release()
    return frames


def _ssim_gray(img_a: np.ndarray, img_b: np.ndarray) -> float:
    a = img_a.astype(np.float64)
    b = img_b.astype(np.float64)
    c1 = (0.01 * 255) ** 2
    c2 = (0.03 * 255) ** 2

    mu_a = cv2.GaussianBlur(a, (11, 11), 1.5)
    mu_b = cv2.GaussianBlur(b, (11, 11), 1.5)
    mu_a2 = mu_a * mu_a
    mu_b2 = mu_b * mu_b
    mu_ab = mu_a * mu_b

    sigma_a2 = cv2.GaussianBlur(a * a, (11, 11), 1.5) - mu_a2
    sigma_b2 = cv2.GaussianBlur(b * b, (11, 11), 1.5) - mu_b2
    sigma_ab = cv2.GaussianBlur(a * b, (11, 11), 1.5) - mu_ab

    num = (2 * mu_ab + c1) * (2 * sigma_ab + c2)
    den = (mu_a2 + mu_b2 + c1) * (sigma_a2 + sigma_b2 + c2)
    ssim_map = num / (den + 1e-12)
    return float(np.mean(ssim_map))


def _laplacian_sharpness(gray: np.ndarray) -> float:
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def evaluate_quality(original_path: Path, upscaled_path: Path) -> dict:
    """Compare sampled frames between original and upscaled video for fidelity & sharpness."""
    orig_frames = _sample_frames(original_path, num_samples=6)
    up_frames = _sample_frames(upscaled_path, num_samples=6)

    if not orig_frames or not up_frames:
        return {"verdict": "unknown", "ssim": None, "sharpness_gain_pct": None}

    pair_count = min(len(orig_frames), len(up_frames))
    ssim_scores: list[float] = []
    sharp_before: list[float] = []
    sharp_after: list[float] = []

    for i in range(pair_count):
        orig_gray = cv2.cvtColor(orig_frames[i], cv2.COLOR_BGR2GRAY)
        up_gray = cv2.cvtColor(up_frames[i], cv2.COLOR_BGR2GRAY)

        h, w = orig_gray.shape
        up_downscaled = cv2.resize(up_gray, (w, h), interpolation=cv2.INTER_AREA)

        ssim_scores.append(_ssim_gray(orig_gray, up_downscaled))
        sharp_before.append(_laplacian_sharpness(orig_gray))
        sharp_after.append(_laplacian_sharpness(cv2.resize(up_gray, (w, h), interpolation=cv2.INTER_LINEAR)))

    avg_ssim = float(np.mean(ssim_scores))
    avg_before = max(1e-6, float(np.mean(sharp_before)))
    avg_after = float(np.mean(sharp_after))
    gain_pct = ((avg_after - avg_before) / avg_before) * 100.0

    if avg_ssim >= 0.88:
        verdict = "pass"
    elif avg_ssim >= 0.78:
        verdict = "warn"
    else:
        verdict = "review"

    return {
        "verdict": verdict,
        "ssim": round(avg_ssim, 3),
        "sharpness_gain_pct": round(gain_pct, 1),
    }


def analyze_input_sharpness(video_path: Path) -> dict:
    """Inspect 3 sampled frames to auto-route crisp videos to fast_gan and blurry ones to seedvr2."""
    frames = _sample_frames(video_path, num_samples=3)
    if not frames:
        return {"laplacian": 0.0, "recommended_engine": "fast_gan", "reason": "default"}

    scores = [_laplacian_sharpness(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)) for f in frames]
    avg_lap = float(np.mean(scores))
    if avg_lap < 95.0:
        return {
            "laplacian": round(avg_lap, 1),
            "recommended_engine": "seedvr2",
            "reason": f"Video gốc mờ (độ nét {avg_lap:.0f} < 95) → chọn Pro SeedVR2",
        }
    return {
        "laplacian": round(avg_lap, 1),
        "recommended_engine": "fast_gan",
        "reason": f"Video gốc rõ (độ nét {avg_lap:.0f} ≥ 95) → chọn Siêu tốc AI song song",
    }
