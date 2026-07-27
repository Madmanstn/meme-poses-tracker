"""
Pose Meme Tracker
------------------
Strike a pose in front of your webcam and get matched to a meme photo
that has a similar pose. Uses MediaPipe's Pose Landmarker (Tasks API).

HOW IT WORKS
1. You define a list of POSE_PROFILES, each pointing at a reference image
   (a meme / photo of a pose you want to detect).
2. On startup, the script downloads the pose model (if needed) and runs
   pose detection on each reference image once, storing a normalized
   "pose signature" for it.
3. Every frame from your webcam, it detects your pose, builds the same kind
   of signature, and compares it to every reference signature.
4. If the best match is close enough (above MATCH_THRESHOLD), it shows that
   meme image side-by-side with your webcam feed.

Press 'q' to quit.
"""

import os
import urllib.request
import cv2
import numpy as np
import mediapipe as mp
from dataclasses import dataclass, field
from typing import Optional

BaseOptions = mp.tasks.BaseOptions
PoseLandmarker = mp.tasks.vision.PoseLandmarker
PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

# --------------------------------------------------------------------------
# 1. DEFINE YOUR POSES HERE
#    Put a reference image for each pose in the memes/ folder and add an
#    entry below. name = label shown on screen, path = image file.
# --------------------------------------------------------------------------

@dataclass
class PoseProfile:
    name: str
    path: str
    signature: Optional[np.ndarray] = field(default=None, repr=False)


POSE_PROFILES = [
    PoseProfile(name="Alden", path="memes/alden.jpg"),
    PoseProfile(name="Snake Dragon", path="memes/snake.jpg"),
    PoseProfile(name="Snake Man", path="memes/snakeman.jpg"),
    PoseProfile(name="Peacesign", path="memes/peace.jpg"),
    PoseProfile(name="Barbie", path="memes/barbiearms.jpg"),
    # Rename the "name" values above to whatever you want shown on screen.
    # Add more like this if you add more images to memes/:
    # PoseProfile(name="JB", path="memes/jb.jpg"),
]

# How similar (0-1, higher = stricter) the live pose must be to trigger a match
# Lowered from 0.80 -- that was too strict for real-world camera conditions.
# Watch the [DEBUG] scores printed in the terminal while you pose, then set
# this a little below whatever score your correct pose actually reaches.
MATCH_THRESHOLD = 0.55

# How many landmark-frames to average over before deciding on a match
# (smooths out jitter so it doesn't flicker between poses)
SMOOTHING_FRAMES = 5

MODEL_PATH = "pose_landmarker_lite.task"
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"
)


# --------------------------------------------------------------------------
# 2. MODEL DOWNLOAD
# --------------------------------------------------------------------------

def ensure_model_downloaded():
    if os.path.exists(MODEL_PATH):
        return
    print("Downloading pose model (one-time, ~5-30MB)...")
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    print("Model downloaded.")


# --------------------------------------------------------------------------
# 3. POSE SIGNATURE HELPERS
# --------------------------------------------------------------------------

# Landmark indices we actually compare (MediaPipe Pose, 33 total).
# We deliberately EXCLUDE hips/legs (23-32) because in a close-up webcam
# shot they're off-screen, and the model will guess wildly inaccurate
# positions for them -- which was causing false "matches."
# We keep: nose, eyes, ears, mouth, shoulders, elbows, wrists, hands.
UPPER_BODY_INDICES = list(range(0, 23))


def landmarks_to_signature(landmark_list) -> Optional[np.ndarray]:
    """
    Convert a list of MediaPipe NormalizedLandmark objects into a vector
    that is invariant to the person's position in frame and their distance
    from the camera, so it only captures the *shape* of the pose.

    Uses shoulders (not hips) as the reference point, since shoulders are
    reliably visible even in close, upper-body-only webcam framing.
    """
    if not landmark_list:
        return None

    pts = np.array([[lm.x, lm.y] for lm in landmark_list])  # (33, 2)

    # Normalize by shoulder center (translation invariance)
    left_shoulder, right_shoulder = pts[11], pts[12]
    center = (left_shoulder + right_shoulder) / 2.0
    pts = pts - center

    # Normalize by shoulder width (scale invariance)
    shoulder_width = np.linalg.norm(left_shoulder - right_shoulder)
    if shoulder_width < 1e-6:
        shoulder_width = 1e-6
    pts = pts / shoulder_width

    # Only keep upper-body points -- these are what actually differ
    # between poses (arm position, hand-to-face gestures, head tilt, etc).
    pts = pts[UPPER_BODY_INDICES]

    return pts.flatten()


def similarity(sig_a: np.ndarray, sig_b: np.ndarray) -> float:
    """
    Similarity between two pose signatures based on average per-point
    distance (in shoulder-width units), mapped to 0-1 via exp decay.
    This is more sensitive to arm/hand position than cosine similarity,
    which tends to be dominated by whichever points move the least.
    """
    if sig_a is None or sig_b is None:
        return 0.0
    a = sig_a.reshape(-1, 2)
    b = sig_b.reshape(-1, 2)
    point_distances = np.linalg.norm(a - b, axis=1)
    avg_dist = float(np.mean(point_distances))
    return float(np.exp(-avg_dist * 1.5))  # tune the 1.5 to be stricter/looser


def build_reference_signatures():
    """Run pose detection once on each reference image and cache the signature."""
    options = PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=VisionRunningMode.IMAGE,
    )
    with PoseLandmarker.create_from_options(options) as landmarker:
        for profile in POSE_PROFILES:
            if not os.path.exists(profile.path):
                print(f"[WARN] Missing reference image for '{profile.name}': {profile.path}")
                continue

            mp_image = mp.Image.create_from_file(profile.path)
            result = landmarker.detect(mp_image)

            if not result.pose_landmarks:
                print(f"[WARN] No pose detected in reference image for '{profile.name}'")
                continue

            profile.signature = landmarks_to_signature(result.pose_landmarks[0])
            print(f"[OK] Loaded pose signature for '{profile.name}'")


# --------------------------------------------------------------------------
# 4. MAIN LOOP
# --------------------------------------------------------------------------

def make_side_panel(match: Optional[PoseProfile], height: int, width: int):
    """Build the right-hand panel showing the matched meme, or a placeholder."""
    panel = np.zeros((height, width, 3), dtype=np.uint8)
    panel[:] = (40, 40, 40)

    if match is not None and os.path.exists(match.path):
        meme = cv2.imread(match.path)
        if meme is not None:
            h, w = meme.shape[:2]
            scale = min(width / w, height / h)
            new_w, new_h = int(w * scale), int(h * scale)
            meme_resized = cv2.resize(meme, (new_w, new_h))
            y_off = (height - new_h) // 2
            x_off = (width - new_w) // 2
            panel[y_off:y_off + new_h, x_off:x_off + new_w] = meme_resized
    else:
        cv2.putText(panel, "Waiting for a pose match...", (20, height // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200, 200, 200), 2)

    return panel


def draw_landmarks(frame, landmark_list):
    h, w = frame.shape[:2]
    for lm in landmark_list:
        x, y = int(lm.x * w), int(lm.y * h)
        cv2.circle(frame, (x, y), 3, (0, 255, 0), -1)


def main():
    ensure_model_downloaded()

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERROR] Could not open webcam.")
        return

    # Request a modest capture resolution so the display window stays a
    # reasonable size (like the reference screenshot) instead of filling
    # the whole screen at the camera's native resolution.
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    print("Loading reference pose signatures...")
    build_reference_signatures()

    options = PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=VisionRunningMode.VIDEO,
    )

    recent_matches = []  # for smoothing
    frame_index = 0
    fps = cap.get(cv2.CAP_PROP_FPS) or 30

    window_name = "Pose Meme Tracker (press 'q' to quit)"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    with PoseLandmarker.create_from_options(options) as landmarker:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("[ERROR] Failed to read frame from webcam.")
                break

            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

            timestamp_ms = int((frame_index / fps) * 1000)
            frame_index += 1
            result = landmarker.detect_for_video(mp_image, timestamp_ms)

            best_profile = None
            best_score = 0.0
            all_scores = {}

            if result.pose_landmarks:
                live_landmarks = result.pose_landmarks[0]
                draw_landmarks(frame, live_landmarks)
                live_sig = landmarks_to_signature(live_landmarks)

                for profile in POSE_PROFILES:
                    if profile.signature is None:
                        continue
                    score = similarity(live_sig, profile.signature)
                    all_scores[profile.name] = score
                    if score > best_score:
                        best_score = score
                        best_profile = profile

            # DEBUG: print live scores every ~15 frames so you can see how
            # close you're getting to MATCH_THRESHOLD for each pose. Once
            # you've picked a good threshold, feel free to delete this block.
            if all_scores and frame_index % 15 == 0:
                readout = " | ".join(f"{n}: {s:.2f}" for n, s in all_scores.items())
                print(f"[DEBUG] {readout}  (threshold={MATCH_THRESHOLD})")

            # Smooth match decision across recent frames
            recent_matches.append(best_profile if best_score >= MATCH_THRESHOLD else None)
            if len(recent_matches) > SMOOTHING_FRAMES:
                recent_matches.pop(0)

            names = [p.name for p in recent_matches if p is not None]
            stable_match = None
            if names:
                most_common = max(set(names), key=names.count)
                if names.count(most_common) >= (SMOOTHING_FRAMES // 2 + 1):
                    stable_match = next(p for p in POSE_PROFILES if p.name == most_common)

            # Overlay match info on webcam panel
            label = f"{stable_match.name} ({best_score:.0%})" if stable_match else "No match"
            cv2.putText(frame, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                        0.8, (0, 255, 0) if stable_match else (0, 0, 255), 2)

            h, w = frame.shape[:2]
            side_panel = make_side_panel(stable_match, h, w)
            # Reference/meme image on the LEFT, live webcam on the RIGHT
            combined = np.hstack([side_panel, frame])

            cv2.imshow(window_name, combined)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()