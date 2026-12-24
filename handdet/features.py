"""
Skeleton features following the thesis method (chapter 3, modules A1-A2):
pixel coordinates, interpolation of missing joints, wrist-relative
normalization, and per-window position / velocity / acceleration features for
joints and bones.

Shared by training (train.py) and inference (inference.py).
"""
import os

import cv2
import numpy as np

from handdet.data_pipeline import parse_frame_id
from handdet.pipeline import BONE_CONNECTIONS, _assign_hand_slots, create_hand_tracker, create_pose_tracker, read_upright_frames

# x/y are scaled to pixel positions as if the frame were the training videos'
# 1280x720: the short side becomes 720 and both axes get the same factor
# (reference_size), so the same motion gives the same numbers for a 720p and a
# 1080p upload, and a portrait upload is measured in a 720x1280 frame instead
# of being squashed into 1280x720.
REFERENCE_HEIGHT = 720

# Frames per model input window; training and inference must agree on it.
WINDOW_SIZE = 30

HANDS = ("left", "right")
_SLOT_TO_HAND = {"Left": "left", "Right": "right"}


def reference_size(width, height):
    """A frame's size in reference pixels: short side scaled to REFERENCE_HEIGHT, aspect ratio kept."""
    scale = REFERENCE_HEIGHT / min(width, height)
    return width * scale, height * scale


def detect_hand_coords(image, hands, z_pixels=False):
    """
    One frame -> {"left": (21, 3) or None, "right": (21, 3) or None}, keyed by
    MediaPipe's handedness slot. x/y in reference pixels (reference_size), z
    as MediaPipe reports it. `hands` is a tracker from pipeline.create_hand_tracker().
    MediaPipe gives z on roughly the scale of x, as a fraction of the image
    width; z_pixels puts it in reference pixels like x.
    """
    labels, scores, hands_landmarks = hands.process(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    coords = {"left": None, "right": None}
    if hands_landmarks:
        width, height = reference_size(image.shape[1], image.shape[0])
        depth = width if z_pixels else 1.0
        slots = _assign_hand_slots(labels, scores, [np.mean([lm.x for lm in hl]) for hl in hands_landmarks])
        for hand_landmarks, slot in zip(hands_landmarks, slots):
            if slot is None:
                continue
            coords[_SLOT_TO_HAND[slot]] = np.array(
                [[lm.x * width, lm.y * height, lm.z * depth] for lm in hand_landmarks],
                dtype=np.float32,
            )
    return coords


def fill_missing(coords):
    """
    coords: (N, 21, 3) with NaN rows where the hand was not detected.
    Frames after the first detection are filled by linear interpolation
    between the surrounding detections (held at the last detection once there
    is no later one); frames before the first detection have no history and
    are zero (thesis A13).
    """
    coords = np.asarray(coords, dtype=np.float32)
    detected = ~np.isnan(coords).any(axis=(1, 2))
    filled = np.zeros_like(coords)
    if not detected.any():
        return filled
    known = np.flatnonzero(detected)
    frames = np.arange(len(coords))
    flat = coords.reshape(len(coords), -1)
    out = np.stack([np.interp(frames, known, flat[known, k]) for k in range(flat.shape[1])], axis=1)
    out[: known[0]] = 0.0
    return out.reshape(coords.shape).astype(np.float32)


def wrist_relative(coords):
    """(N, 21, 3) -> same shape, every joint relative to that frame's wrist (joint 0)."""
    return coords - coords[:, 0:1, :]


_IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png")


def iter_frames(source):
    """
    Yield (frame_index, image) in order from a video file or from a directory
    of frame images. For a directory the index is the number in the file name
    (frame_0026.jpg -> 26), which is what the label CSV's frame_id refers to.
    """
    if os.path.isdir(source):
        names = [n for n in os.listdir(source) if n.lower().endswith(_IMAGE_EXTENSIONS)]
        for index, name in sorted((parse_frame_id(n), n) for n in names):
            image = cv2.imread(os.path.join(source, name))
            if image is None:
                raise ValueError(f"Cannot read image: {os.path.join(source, name)}")
            yield index, image
    else:
        yield from enumerate(read_upright_frames(source))


def source_frame_count(source):
    """Number of frames a video file or frame-image directory holds (the video's own count may be approximate)."""
    if os.path.isdir(source):
        return sum(1 for n in os.listdir(source) if n.lower().endswith(_IMAGE_EXTENSIONS))
    cap = cv2.VideoCapture(source)
    count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return max(count, 0)


def video_fps(source):
    """Frame rate of a video file; None for a frame-image directory or when the file does not say."""
    if os.path.isdir(source):
        return None
    cap = cv2.VideoCapture(source)
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    return fps if fps > 0 else None


def resample_to_fps(positions, fps, target_fps):
    """
    (N, 21, 3) positions sampled at fps -> the same motion sampled at
    target_fps, by linear interpolation in time. Velocity and acceleration are
    frame-to-frame differences, so without this a 60fps video gives half the
    velocity of the same stroke filmed at the 30fps the model was trained on.
    """
    positions = np.asarray(positions, dtype=np.float32)
    if len(positions) < 2:
        return positions
    duration = (len(positions) - 1) / fps
    target_times = np.arange(0.0, duration + 1e-9, 1.0 / target_fps)
    source_times = np.arange(len(positions)) / fps
    flat = positions.reshape(len(positions), -1)
    out = np.stack([np.interp(target_times, source_times, flat[:, k]) for k in range(flat.shape[1])], axis=1)
    return out.reshape((len(target_times),) + positions.shape[1:]).astype(np.float32)


# A pose wrist farther than this many palm lengths from the hand's wrist is
# not that hand's arm.
ARM_MATCH_PALMS = 2.0


def match_elbow(hand_coords, arms, frame_size):
    """
    One detected hand (21, 3) in reference pixels and the pose arms of the same
    frame [(elbow, wrist)] in normalized coordinates -> that hand's elbow (x, y)
    in reference pixels, or None. frame_size is the frame's reference_size().
    The arm whose wrist is nearest the hand's wrist is taken, if it is within
    ARM_MATCH_PALMS palm lengths; pose left/right labels are not trusted.
    """
    width, height = frame_size
    wrist = hand_coords[WRIST, :2]
    palm = float(np.linalg.norm(hand_coords[MIDDLE_MCP, :2] - wrist)) or 1.0
    best, best_distance = None, ARM_MATCH_PALMS * palm
    for elbow, arm_wrist in arms:
        arm_wrist = np.array([arm_wrist[0] * width, arm_wrist[1] * height])
        distance = float(np.linalg.norm(arm_wrist - wrist))
        if distance <= best_distance:
            best = np.array([elbow[0] * width, elbow[1] * height], dtype=np.float32)
            best_distance = distance
    return best


def extract_raw_tracks(source, on_frame=None, with_pose=False, z_pixels=False):
    """
    Video file or frame-image directory -> (hands, elbows):
    hands {"left": (N, 21, 3), "right": ...} in reference-frame pixels, NaN
    where the hand was not detected (z as in detect_hand_coords); elbows
    {"left": (N, 2), ...} likewise,
    all NaN unless with_pose (the body model makes extraction several times
    slower: about 4x in one CPU test, including model loading).
    N is the highest frame index + 1. on_frame(frames_done) is called after
    each frame.
    """
    detected = {hand: {} for hand in HANDS}
    elbow_found = {hand: {} for hand in HANDS}
    last_index = -1
    pose = create_pose_tracker() if with_pose else None
    try:
        with create_hand_tracker() as tracker:
            for done, (index, image) in enumerate(iter_frames(source), start=1):
                last_index = index
                if on_frame is not None:
                    on_frame(done)
                coords = detect_hand_coords(image, tracker, z_pixels)
                arms = pose.arms(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)) if pose else []
                frame_size = reference_size(image.shape[1], image.shape[0])
                for hand in HANDS:
                    if coords[hand] is not None:
                        detected[hand][index] = coords[hand]
                        elbow = match_elbow(coords[hand], arms, frame_size) if arms else None
                        if elbow is not None:
                            elbow_found[hand][index] = elbow
    finally:
        if pose:
            pose.close()
    if last_index < 0:
        raise ValueError(f"No frames could be read from {source}")

    raw, elbows = {}, {}
    for hand in HANDS:
        raw[hand] = np.full((last_index + 1, 21, 3), np.nan, dtype=np.float32)
        for index, coords in detected[hand].items():
            raw[hand][index] = coords
        elbows[hand] = np.full((last_index + 1, 2), np.nan, dtype=np.float32)
        for index, elbow in elbow_found[hand].items():
            elbows[hand][index] = elbow
    return raw, elbows


def extract_raw_hand_coords(source, on_frame=None):
    """
    Video file or frame-image directory -> {"left": (N, 21, 3), "right": ...}
    in reference-frame pixels, NaN where the hand was not detected. N is the
    highest frame index + 1. on_frame(frames_done) is called after each frame.
    """
    return extract_raw_tracks(source, on_frame)[0]


def detection_rates(raw):
    """Fraction of frames in which each hand was detected."""
    return {hand: float((~np.isnan(coords).any(axis=(1, 2))).mean()) for hand, coords in raw.items()}


def extract_hand_positions(source, on_frame=None):
    """
    Video file or frame-image directory ->
    ({"left": (N, 21, 3), "right": (N, 21, 3)}, detection rates). Positions
    are interpolated and wrist-relative, ready for window_features().
    """
    positions, _, rates, _ = extract_hand_tracks(source, on_frame)
    return positions, rates


def extract_hand_tracks(source, on_frame=None, with_pose=False, palm_scale=False):
    """
    Like extract_hand_positions, plus each hand's wrist height and angle and
    which frames the hand was really detected in: returns (positions,
    hand_states {"left": (N, 2), ...}, detection rates, detected {"left": (N,) bool, ...}).
    with_pose measures the wrist angle against the forearm (see hand_state).
    palm_scale divides the positions by the hand's median palm length in the
    video, so a hand twice as far from the camera gives the same numbers (flow
    report F4). z shrinks with the hand like x and y do, so it is put in
    pixels first (detect_hand_coords z_pixels) and divided the same way.
    """
    raw, elbows = extract_raw_tracks(source, on_frame, with_pose, palm_scale)
    positions = {hand: wrist_relative(fill_missing(coords)) for hand, coords in raw.items()}
    if palm_scale:
        for hand, coords in raw.items():
            positions[hand] /= palm_length(coords)
    states = {hand: hand_state(coords, elbows[hand] if with_pose else None) for hand, coords in raw.items()}
    detected = {hand: ~np.isnan(coords).any(axis=(1, 2)) for hand, coords in raw.items()}
    return positions, states, detection_rates(raw), detected


def long_gaps(detected, max_frames):
    """
    (N,) detected flags -> (N,) bool, True inside every run of undetected
    frames longer than max_frames. fill_missing bridges any gap; over a long
    one the "motion" it produces is made up (flow report H2).
    """
    detected = np.asarray(detected, dtype=bool)
    gaps = np.zeros(len(detected), dtype=bool)
    start = None
    for i, seen in enumerate(np.append(detected, True)):
        if not seen and start is None:
            start = i
        elif seen and start is not None:
            if i - start > max_frames:
                gaps[start:i] = True
            start = None
    return gaps


WRIST, MIDDLE_MCP = 0, 9


def _fill_all(values):
    """(N, K) with NaN rows -> linearly interpolated, held flat before the first and after the last known row."""
    values = np.asarray(values, dtype=np.float64)
    known = ~np.isnan(values).any(axis=1)
    frames = np.arange(len(values))
    return np.stack([np.interp(frames, frames[known], values[known, k]) for k in range(values.shape[1])], axis=1)


def palm_length(raw_coords):
    """Median wrist-to-middle-knuckle distance (x, y) over the frames the hand was detected in; 1.0 if never."""
    coords = np.asarray(raw_coords, dtype=np.float32)
    detected = ~np.isnan(coords).any(axis=(1, 2))
    if not detected.any():
        return 1.0
    return float(np.median(np.linalg.norm(coords[detected, MIDDLE_MCP, :2] - coords[detected, WRIST, :2], axis=1))) or 1.0


def hand_state(raw_coords, elbows=None):
    """
    One hand's raw coordinates (N, 21, 3), NaN where undetected -> (N, 2):
    wrist height and wrist angle per frame.

    The thesis defines the high and low positions by the wrist angle (table
    4.2), and the user decided both the height and the angle are used (see
    TRAINING_DESIGN.md 6.4). Both are measured from the raw coordinates,
    because wrist-relative positions have the hand's height removed.

    - Height: how far the wrist is above the lowest wrist position seen in
      this video, in palm lengths (wrist to middle-finger knuckle), so it does
      not depend on how far the camera is.
    - Angle: with elbows (N, 2) from the body model, the real wrist angle:
      the signed angle in the image between the forearm (elbow -> wrist) and
      the hand (wrist -> middle-finger knuckle), in radians, 0 = straight.
      Frames without an elbow are interpolated from the frames that have one.
      Without elbows (or none found), the palm's direction in the image
      (0 = pointing straight up) stands in for it, since the hand model has
      no forearm point.

    Frames are interpolated like the positions; frames before the first
    detection are 0.
    """
    filled = fill_missing(raw_coords)
    detected = ~np.isnan(np.asarray(raw_coords, dtype=np.float32)).any(axis=(1, 2))
    states = np.zeros((len(filled), 2), dtype=np.float32)
    if not detected.any():
        return states
    palm = filled[:, MIDDLE_MCP, :2] - filled[:, WRIST, :2]
    wrist_y = filled[:, WRIST, 1]
    lowest = float(wrist_y[detected].max())  # image y grows downward
    first = int(np.flatnonzero(detected)[0])
    states[first:, 0] = (lowest - wrist_y[first:]) / palm_length(raw_coords)
    if elbows is not None and (~np.isnan(np.asarray(elbows, dtype=np.float32)).any(axis=1)).any():
        forearm = filled[:, WRIST, :2] - _fill_all(elbows)
        cross = forearm[:, 0] * palm[:, 1] - forearm[:, 1] * palm[:, 0]
        dot = (forearm * palm).sum(axis=1)
        states[first:, 1] = np.unwrap(np.arctan2(cross[first:], dot[first:]))
    else:
        states[first:, 1] = np.unwrap(np.arctan2(palm[first:, 0], -palm[first:, 1]))
    return states


def resample_length(values, length):
    """Stretch or squeeze a sequence (T, ...) to `length` frames by linear interpolation in time."""
    values = np.asarray(values, dtype=np.float32)
    source = np.linspace(0.0, 1.0, len(values))
    target = np.linspace(0.0, 1.0, length)
    flat = values.reshape(len(values), -1)
    out = np.stack([np.interp(target, source, flat[:, k]) for k in range(flat.shape[1])], axis=1)
    return out.reshape((length,) + values.shape[1:]).astype(np.float32)


def _with_velocity_and_acceleration(values, backward=False):
    """
    (T, K, 3) -> (T, K, 9): value, frame-to-frame velocity, acceleration.
    Differencing leaves one fewer velocity and two fewer accelerations than
    frames; the tail is zero-padded (thesis A23). With backward, velocity is
    this frame minus the previous one and the padding is at the start instead
    (flow report F2): the window's label and the LSTM's output are both
    taken at the last frame, which the thesis layout leaves without motion.
    """
    velocity = np.zeros_like(values)
    acceleration = np.zeros_like(values)
    if backward:
        velocity[1:] = values[1:] - values[:-1]
        acceleration[2:] = velocity[2:] - velocity[1:-1]
    else:
        velocity[:-1] = values[1:] - values[:-1]
        acceleration[:-2] = velocity[1:-1] - velocity[:-2]
    return np.concatenate([values, velocity, acceleration], axis=-1)


def window_state_features(states, backward=False):
    """One window of one hand's (T, 2) wrist height and angle -> (T, 6): values, velocity, acceleration."""
    return _with_velocity_and_acceleration(states, backward)


def window_features(positions, backward=False):
    """
    One window of one hand's wrist-relative positions (T, 21, 3) ->
    (joint features (T, 21, 9), bone features (T, 20, 9)) (thesis A22).
    """
    bones = np.stack([positions[:, j2] - positions[:, j1] for j1, j2 in BONE_CONNECTIONS], axis=1)
    return _with_velocity_and_acceleration(positions, backward), _with_velocity_and_acceleration(bones, backward)


# x of position, velocity and acceleration in the 9 joint / bone channels,
# and the wrist angle with its velocity and acceleration in the 6 state channels.
_X_CHANNELS = [0, 3, 6]
_ANGLE_CHANNELS = [1, 3, 5]


def window_inputs(positions, states, hand, backward=False, mirror_hands=False):
    """
    One window of one hand: positions (T, 21, 3), states (T, 2) -> (joint
    features, bone features, state features, model slot). Training and
    inference both build windows here, so they always match.

    mirror_hands (flow report F5): the right hand is mirrored left-to-right
    (x and the wrist angle change sign) and fed through the left-hand slot,
    so both hands train the same weights instead of each its own half.
    """
    joints, bones = window_features(positions, backward)
    state_features = window_state_features(states, backward)
    if mirror_hands and hand == "right":
        joints, bones, state_features = joints.copy(), bones.copy(), state_features.copy()
        joints[..., _X_CHANNELS] *= -1
        bones[..., _X_CHANNELS] *= -1
        state_features[..., _ANGLE_CHANNELS] *= -1
        hand = "left"
    return joints, bones, state_features, hand


class FeatureScaler:
    """Per-channel standardization, fitted on training windows only."""

    def __init__(self, joint_mean, joint_std, bone_mean, bone_std, state_mean=None, state_std=None):
        self.joint_mean, self.joint_std = joint_mean, joint_std
        self.bone_mean, self.bone_std = bone_mean, bone_std
        self.state_mean, self.state_std = state_mean, state_std

    @classmethod
    def fit(cls, joint_windows, bone_windows, state_windows=None):
        joints = np.concatenate([w.reshape(-1, 9) for w in joint_windows])
        bones = np.concatenate([w.reshape(-1, 9) for w in bone_windows])
        state_mean = state_std = None
        if state_windows is not None:
            states = np.concatenate([w.reshape(-1, w.shape[-1]) for w in state_windows])
            state_mean, state_std = states.mean(axis=0), states.std(axis=0) + 1e-6
        return cls(joints.mean(axis=0), joints.std(axis=0) + 1e-6, bones.mean(axis=0), bones.std(axis=0) + 1e-6,
                   state_mean, state_std)

    def transform(self, joint_window, bone_window):
        return (joint_window - self.joint_mean) / self.joint_std, (bone_window - self.bone_mean) / self.bone_std

    def transform_state(self, state_window):
        return (state_window - self.state_mean) / self.state_std

    def state_dict(self):
        return {k: None if v is None else np.asarray(v, dtype=np.float32).tolist() for k, v in vars(self).items()}

    @classmethod
    def from_state_dict(cls, state):
        # Checkpoints from before the hand-state option have no state_* keys.
        return cls(**{k: None if v is None else np.asarray(v, dtype=np.float32) for k, v in state.items()})


def pack_model_input(joint_window, bone_window, hand):
    """
    (T, 21, 9) joints + (T, 20, 9) bones of one hand -> model input (T, 62, 9).
    Joints 0-20 are the left-hand slot, 21-41 the right-hand slot; the other
    hand's slot stays zero so the model sees one hand at a time.
    """
    packed = np.zeros((joint_window.shape[0], 62, 9), dtype=np.float32)
    offset = 0 if hand == "left" else 21
    packed[:, offset:offset + 21] = joint_window
    packed[:, 42:] = bone_window
    return packed
