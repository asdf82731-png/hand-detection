import os
import cv2
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions, vision
import numpy as np
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# === MediaPipe Hands Setup ===

HAND_MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hand_landmarker.task")

# The legacy mp.solutions.hands API this pipeline was built on is gone from
# current MediaPipe. HandLandmarker runs the same models but reports the
# opposite handedness label for the same image, so labels are swapped back:
# the hand slots (and the trained model's left/right features) must not flip.
_LEGACY_LABEL = {"Left": "Right", "Right": "Left"}

# Tracking mode needs increasing timestamps; frames are fed in order, so a
# nominal frame period is enough.
_FRAME_PERIOD_MS = 33


class _Hands:
    """MediaPipe HandLandmarker, static (one image at a time) or tracking (one video's frames in order)."""

    def __init__(self, tracking):
        self._tracking = tracking
        self._timestamp_ms = 0
        self._landmarker = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=HAND_MODEL_PATH),
            running_mode=vision.RunningMode.VIDEO if tracking else vision.RunningMode.IMAGE,
            num_hands=2,
            min_hand_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        ))

    def process(self, image_rgb):
        """
        Returns (labels, scores, hand_landmarks), one entry per detected hand:
        handedness label ("Left"/"Right", legacy convention), its score, and
        the hand's 21 landmarks (each with .x, .y, .z).
        """
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(image_rgb))
        if self._tracking:
            result = self._landmarker.detect_for_video(image, self._timestamp_ms)
            self._timestamp_ms += _FRAME_PERIOD_MS
        else:
            result = self._landmarker.detect(image)
        labels = [_LEGACY_LABEL[h[0].category_name] for h in result.handedness]
        scores = [h[0].score for h in result.handedness]
        return labels, scores, result.hand_landmarks

    def close(self):
        self._landmarker.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


mp_hands = _Hands(tracking=False)


POSE_MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pose_landmarker_lite.task")
# MediaPipe Pose landmark indices: (elbow, wrist) for the person's left and right arm.
POSE_ARMS = ((13, 15), (14, 16))
POSE_MIN_VISIBILITY = 0.5


class _Pose:
    """
    MediaPipe PoseLandmarker in tracking mode, used only for the elbows: the
    hand model has no forearm point, so the real wrist angle (forearm vs hand)
    needs the body model. One per video, frames in order.
    """

    def __init__(self):
        self._timestamp_ms = 0
        self._landmarker = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=POSE_MODEL_PATH),
            running_mode=vision.RunningMode.VIDEO,
        ))

    def arms(self, image_rgb):
        """
        Returns [(elbow (x, y), wrist (x, y))] in normalized image coordinates
        for each arm whose elbow and wrist are both clearly visible.
        """
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(image_rgb))
        result = self._landmarker.detect_for_video(image, self._timestamp_ms)
        self._timestamp_ms += _FRAME_PERIOD_MS
        if not result.pose_landmarks:
            return []
        landmarks = result.pose_landmarks[0]
        arms = []
        for elbow, wrist in POSE_ARMS:
            e, w = landmarks[elbow], landmarks[wrist]
            if min(e.visibility, w.visibility) >= POSE_MIN_VISIBILITY:
                arms.append(((e.x, e.y), (w.x, w.y)))
        return arms

    def close(self):
        self._landmarker.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def create_pose_tracker():
    """Tracking-mode body pose for the elbows; one per video, like create_hand_tracker()."""
    return _Pose()


def create_hand_tracker():
    """
    Tracking-mode MediaPipe Hands. It carries state from frame to frame, so
    create one per video and feed it that video's frames in order — never
    share one across videos or requests.
    """
    return _Hands(tracking=True)

_ROTATIONS = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}


def read_upright_frames(video_path):
    """
    Yield the video's frames the way a player shows them. Phone videos often
    store the frames rotated together with a rotation tag; whether OpenCV
    applies that tag depends on how it was built, so its own handling is
    switched off and the rotation is applied here.
    """
    cap = cv2.VideoCapture(video_path)
    cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 0)
    rotation = _ROTATIONS.get(int(cap.get(cv2.CAP_PROP_ORIENTATION_META)) % 360)
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        yield frame if rotation is None else cv2.rotate(frame, rotation)
    cap.release()


BONE_CONNECTIONS = [
    (0,1), (1,2), (2,3), (3,4),    # Thumb
    (0,5), (5,6), (6,7), (7,8),     # Index
    (0,9), (9,10), (10,11), (11,12), # Middle
    (0,13), (13,14), (14,15), (15,16), # Ring
    (0,17), (17,18), (18,19), (19,20)  # Pinky
]

# Two detections whose centres are closer than this (normalized image width)
# are the same physical hand detected twice.
DUPLICATE_HAND_X_DISTANCE = 0.1


def _assign_hand_slots(labels, scores, center_xs):
    """
    Decide which slot ("Left"/"Right", or None to drop) each detection fills.

    MediaPipe sometimes gives both hands the same handedness label, which
    used to make one hand overwrite the other. When that happens: if the two
    detections sit on top of each other they are one hand seen twice, so only
    the higher-scoring one is kept; otherwise they are two hands and are
    split by screen position, matching what MediaPipe itself does on upright
    frames it labels unambiguously (screen-left hand -> "Left", screen-right
    -> "Right").
    """
    if len(labels) == 2 and labels[0] == labels[1]:
        if abs(center_xs[0] - center_xs[1]) < DUPLICATE_HAND_X_DISTANCE:
            keep = 0 if scores[0] >= scores[1] else 1
            return [labels[i] if i == keep else None for i in range(2)]
        screen_left = 0 if center_xs[0] < center_xs[1] else 1
        return ["Left" if i == screen_left else "Right" for i in range(2)]
    return list(labels)


# Metrics & Confusion Matrices

# Stroke names the API reports; the model's first four classes (data_pipeline.LABELS) in the same order.
STROKE_NAMES = ["Full", "Down", "Up", "Tab"]


def _evaluate_hand_events(events):
    """Confusion matrix, per-event counts and accuracy for one hand's detected events (label indices)."""
    if not events:
        cm = np.zeros((len(STROKE_NAMES), len(STROKE_NAMES)), dtype=int)
        counts = {label: 0 for label in STROKE_NAMES}
        accuracy_per_class = {label: 0.0 for label in STROKE_NAMES}
        return cm, counts, accuracy_per_class

    preds = np.array(events)

    # TEMP GROUND TRUTH: assume all detected events belong to the same label (for test/demo)
    true_label = int(preds[0]) if len(set(events)) == 1 else 1
    y_true = np.full_like(preds, true_label)

    cm = confusion_matrix(y_true, preds, labels=range(len(STROKE_NAMES)))

    accuracy_per_class = {}
    for i, label in enumerate(STROKE_NAMES):
        total = cm[i].sum()
        correct = cm[i, i]
        accuracy = (correct / total * 100) if total else 0.0
        accuracy_per_class[label] = round(accuracy, 2)

    counts = {label: int(count) for label, count in zip(STROKE_NAMES, cm.sum(axis=0))}
    return cm, counts, accuracy_per_class


# Thesis 4.6.6: below this accuracy a stroke type gets an improvement
# suggestion, at or above it a positive one.
SUGGESTION_THRESHOLD = 90


def expected_count_accuracy(counts, expected):
    """
    Thesis 4.6.5: accuracy = correctly recognized strokes / actual strokes,
    per stroke type. The actual count comes from the user (how many of each
    stroke they set out to play); without it there is no actual count and
    this accuracy cannot be computed. Detected strokes beyond the actual
    count are not counted as correct, so correct = min(detected, actual).
    This checks the counts only, not which detected stroke matches which
    played one. Types the user gave no count (or 0) for get None.
    """
    accuracy = {}
    for label in STROKE_NAMES:
        actual = (expected or {}).get(label)
        accuracy[label] = round(min(counts[label], actual) / actual * 100, 2) if actual else None
    return accuracy


def build_suggestions(hand_results, threshold=SUGGESTION_THRESHOLD):
    """
    hand_results: [(hand name, counts, accuracy per stroke type, whether the
    accuracy comes from user-supplied expected counts)]. A type with
    no accuracy (None), or with no detected strokes when the accuracy is the
    self-consistency score, gets no suggestion: there is nothing to judge.
    """
    suggestions = []
    for hand_name, counts, accuracy_per_class, from_expected in hand_results:
        for label, accuracy in accuracy_per_class.items():
            if accuracy is None or (not from_expected and counts[label] == 0):
                continue
            if accuracy < threshold:
                suggestions.append(f"Try making the {hand_name} hand's '{label}' gesture more distinct — it reached {accuracy:.0f}%, below {threshold}%.")
            else:
                suggestions.append(f"The {hand_name} hand's '{label}' strokes were stable ({accuracy:.0f}%) — keep it up.")
    return suggestions


def evaluate_event_metrics(left_events, right_events, cm_base_url, vid_id, static_dir, expected=None):
    """
    Response fields from each hand's detected stroke events (lists of indices
    into STROKE_NAMES). expected: optional {"left": {"Full": n, ...}, "right": {...}},
    the number of each stroke the user set out to play. With it, accuracy is
    the thesis definition (expected_count_accuracy); without it, the
    self-consistency score, which is not measured against anything real.
    """
    left_cm, left_counts, left_accuracy = _evaluate_hand_events(left_events)
    right_cm, right_counts, right_accuracy = _evaluate_hand_events(right_events)
    from_expected = {hand: bool(expected and expected.get(hand)) for hand in ("left", "right")}
    if from_expected["left"]:
        left_accuracy = expected_count_accuracy(left_counts, expected["left"])
    if from_expected["right"]:
        right_accuracy = expected_count_accuracy(right_counts, expected["right"])

    # Save confusion matrix as image
    def save_cm(cm, hand):
        fig, ax = plt.subplots()
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=STROKE_NAMES, yticklabels=STROKE_NAMES, cbar=False)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_title(f"{hand} Hand Confusion Matrix")
        img_path = os.path.join(static_dir, f"{hand}_{vid_id}.png")
        plt.savefig(img_path)
        plt.close()
        return f"{cm_base_url}/{hand}_{vid_id}.png"

    left_cm_url = save_cm(left_cm, "Left")
    right_cm_url = save_cm(right_cm, "Right")

    suggestions = build_suggestions([
        ("left", left_counts, left_accuracy, from_expected["left"]),
        ("right", right_counts, right_accuracy, from_expected["right"]),
    ])

    return {
        "left_hand_counts": left_counts,
        "right_hand_counts": right_counts,
        "left_hand_accuracy": left_accuracy,
        "right_hand_accuracy": right_accuracy,
        "left_confusion_matrix_url": left_cm_url,
        "right_confusion_matrix_url": right_cm_url,
        "suggestions": suggestions,
        "accuracy_basis": {hand: "expected_counts" if used else "self_consistency" for hand, used in from_expected.items()},
    }
