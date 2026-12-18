"""Camera motion estimation for bezel-framed and close-up video captures."""

import threading

import cv2
import numpy as np

from decoder_api.screen_detector import detect_screen_quad

_ORB_LOCK = threading.Lock()
if cv2.ocl.haveOpenCL():
    cv2.ocl.setUseOpenCL(False)


def _working_size(frame: np.ndarray, limit: int) -> tuple[int, int]:
    h, w = frame.shape[:2]
    factor = min(1., limit / max(h, w))
    return round(w * factor), round(h * factor)


def _gray(frame: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    small = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)


def stabilize_bezel(frames: list[np.ndarray], quad: list[list[float]]) -> tuple[list[np.ndarray], int]:
    """Align a camera against the room and bezel, excluding the picture interior."""
    h, w = frames[0].shape[:2]
    size = _working_size(frames[0], 640)
    width, height = size
    polygon = np.rint(np.asarray(quad) * [width - 1, height - 1]).astype(np.int32)
    interior = cv2.fillConvexPoly(np.zeros((height, width), np.uint8), polygon, 255)
    surround = cv2.dilate(interior, np.ones((31, 31), np.uint8))
    ring = cv2.subtract(surround, interior)
    anchor = _gray(frames[0], size)
    # A stable black bar beside the boundary is usable as part of the edge.
    # Only the narrow dark strip that stays dark across reference samples qualifies.
    strip = cv2.subtract(interior, cv2.erode(interior, np.ones((9, 9), np.uint8)))
    samples = [anchor, _gray(frames[len(frames) // 2], size), _gray(frames[-1], size)]
    static_dark = np.max(samples, axis=0) <= 19
    ring[(strip > 0) & static_dark] = 255
    a = anchor.astype(np.float32) * (ring / 255).astype(np.float32)
    exterior = cv2.bitwise_not(cv2.dilate(interior, np.ones((13, 13), np.uint8)))
    landmarks = cv2.goodFeaturesToTrack(anchor, 160, .015, 7, mask=exterior)
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 16, .0001)
    convert = np.diag([width / w, height / h, 1.])
    undo = np.diag([w / width, h / height, 1.])
    target = np.float32(np.asarray(quad) * [w - 1, h - 1])
    aligned = [frames[0]]
    corrected = 0
    for frame in frames[1:]:
        small = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
        current = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
        affine = np.eye(2, 3, dtype=np.float32)
        try:
            score, affine = cv2.findTransformECC(anchor, current, affine, cv2.MOTION_AFFINE, criteria, ring, 5)
        except cv2.error:
            b = current.astype(np.float32) * (ring / 255).astype(np.float32)
            (dx, dy), score = cv2.phaseCorrelate(a, b)
            affine = np.float32([[1, 0, dx], [0, 1, dy]])

        def plausible(transform):
            return (np.linalg.norm(transform[:, 2]) <= width * .06
                    and np.linalg.norm(transform[:, :2] - np.eye(2)) <= .10)

        valid = score >= .42 and plausible(affine)
        if not valid and landmarks is not None and len(landmarks) >= 8:
            moved, forward, _ = cv2.calcOpticalFlowPyrLK(anchor, current, landmarks, None)
            if moved is not None:
                returned, backward, _ = cv2.calcOpticalFlowPyrLK(current, anchor, moved, None)
                if returned is not None:
                    error = np.linalg.norm((returned - landmarks)[:, 0], axis=1)
                    reliable = forward.ravel().astype(bool) & backward.ravel().astype(bool) & (error < .9)
                    if reliable.sum() >= 8:
                        tracked, inliers = cv2.estimateAffinePartial2D(landmarks[reliable], moved[reliable],
                                                                       ransacReprojThreshold=1.5)
                        if tracked is not None and inliers.sum() >= 8 and inliers.mean() >= .60 and plausible(tracked):
                            affine, valid = tracked, True
        if valid:
            matrix = undo @ np.vstack((affine, [0, 0, 1])) @ convert
            corrected += int(np.max(np.linalg.norm(cv2.transform(target[None], matrix[:2])[0] - target, axis=1)) > .5)
            result = cv2.warpAffine(frame.astype(np.float32), matrix[:2], (w, h),
                flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REFLECT_101)
            aligned.append(result)
            continue
        outline = detect_screen_quad(small, trim_bezel=False)
        if outline:
            source = np.float32(np.asarray(outline.points) * [w - 1, h - 1])
            if np.max(np.linalg.norm(source - target, axis=1)) <= min(w, h) * .06:
                transform = cv2.getPerspectiveTransform(source, target)
                corrected += int(np.max(np.linalg.norm(source - target, axis=1)) > .5)
                aligned.append(cv2.warpPerspective(frame.astype(np.float32), transform, (w, h),
                    borderMode=cv2.BORDER_REFLECT_101))
    return aligned, corrected


def _perimeter_pose(source: np.ndarray, destination: np.ndarray,
                    size: tuple[int, int]) -> tuple[np.ndarray, np.ndarray] | None:
    if len(source) < 10:
        return None
    pose, inliers = cv2.estimateAffinePartial2D(source, destination, method=cv2.RANSAC,
                                               ransacReprojThreshold=2., maxIters=400)
    if pose is None or inliers.sum() < max(9, .58 * len(source)):
        return None
    if np.linalg.norm(pose[:, :2] - np.eye(2)) > .08:
        return None
    support = inliers.ravel().astype(bool)
    spread = np.ptp(source[support], axis=0) / size
    if spread[0] < .27 or spread[1] < .22:
        # A long, textured strip can establish translation. Extrapolating its
        # rotation or scale across the whole picture needs broader support.
        offsets = destination[support] - source[support]
        delta = np.median(offsets, axis=0)
        deviations = np.linalg.norm(offsets - delta, axis=1)
        if spread.max() < .25 or spread.min() < .03 or np.quantile(deviations, .8) > 2:
            return None
        pose = np.column_stack((np.eye(2), delta))
    if np.linalg.norm(pose[:, 2]) > min(size) * .10:
        return None
    return pose, source[support]


def _track_perimeter_matches(source: np.ndarray, destination: np.ndarray,
                             size: tuple[int, int]) -> tuple[np.ndarray, np.ndarray] | None:
    estimate = _perimeter_pose(source, destination, size)
    if estimate is not None:
        return estimate
    # A moving scene can outvote the room along other edges. Retry the same
    # RANSAC gates on independent strips and reject conflicting estimates.
    x, y = (source / size).T
    center = (x >= .15) & (x <= .85)
    estimates = []
    for mask in (x < .15, x > .85, center & (y < .15), center & (y > .85)):
        proposal = _perimeter_pose(source[mask], destination[mask], size)
        if proposal is not None:
            estimates.append(proposal)
    if not estimates:
        return None
    best = max(estimates, key=lambda item: len(item[1]))
    for pose, support in estimates:
        if len(support) >= .75 * len(best[1]) and np.linalg.norm(pose[:, 2] - best[0][:, 2]) > 3:
            return None
    return best


def stabilize_perimeter(frames: list[np.ndarray]) -> tuple[list[np.ndarray], int]:
    """Return the frames supported by perimeter matches, including negligible motion."""
    size = _working_size(frames[0], 720)
    width, height = size
    h, w = frames[0].shape[:2]
    border = np.full((height, width), 255, np.uint8)
    border[round(height*.15):round(height*.85), round(width*.15):round(width*.85)] = 0
    anchor_gray = np.ascontiguousarray(_gray(frames[0], size), dtype=np.uint8)
    with _ORB_LOCK:
        prev_threads = cv2.getNumThreads()
        cv2.setNumThreads(0)
        try:
            orb = cv2.ORB_create(nfeatures=850, fastThreshold=12, edgeThreshold=18)
            anchor_points, anchor = orb.detectAndCompute(anchor_gray, border)
        finally:
            cv2.setNumThreads(prev_threads)
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    scale = np.diag([width/w, height/h, 1.])
    inverse = np.diag([w/width, h/height, 1.])
    result = [frames[0]]
    corrected = 0
    for frame in frames[1:]:
        gray = np.ascontiguousarray(_gray(frame, size), dtype=np.uint8)
        difference = cv2.absdiff(anchor_gray, gray)
        if cv2.mean(difference)[0] <= 1.25 and cv2.mean(difference, mask=border)[0] <= 1.25:
            result.append(frame)
            continue
        with _ORB_LOCK:
            prev_threads = cv2.getNumThreads()
            cv2.setNumThreads(0)
            try:
                points, descriptors = orb.detectAndCompute(gray, border)
            finally:
                cv2.setNumThreads(prev_threads)
        if anchor is None or descriptors is None or len(descriptors) < 2:
            continue
        pairs = matcher.knnMatch(anchor, descriptors, k=2)
        good = [pair[0] for pair in pairs if len(pair) == 2 and pair[0].distance < .74 * pair[1].distance]
        if len(good) < 10:
            continue
        source = np.float32([anchor_points[match.queryIdx].pt for match in good])
        destination = np.float32([points[match.trainIdx].pt for match in good])
        estimate = _track_perimeter_matches(source, destination, size)
        if estimate is None:
            continue
        pose, support = estimate
        matrix = inverse @ np.vstack((pose, [0, 0, 1])) @ scale
        motion = np.linalg.norm(cv2.transform(support[None], pose)[0] - support, axis=1).mean()
        if motion * w / width > .5:
            corrected += 1
            frame = cv2.warpAffine(frame.astype(np.float32), matrix[:2], (w, h),
                                   flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                   borderMode=cv2.BORDER_REFLECT_101)
        result.append(frame)
    return result, corrected


def stabilize_closeup(frames: list[np.ndarray]) -> tuple[list[np.ndarray], int, int]:
    """Track short translations within shots and reject motion estimates across cuts."""
    size = _working_size(frames[0], 360)
    h, w = frames[0].shape[:2]
    scale = np.array([w / size[0], h / size[1]])
    taper = cv2.createHanningWindow(size, cv2.CV_32F)
    previous = _gray(frames[0], size)
    offset = np.zeros(2)
    aligned = [frames[0]]
    accepted = cuts = 0
    for frame in frames[1:]:
        current = _gray(frame, size)
        before = previous.astype(np.float32)
        after = current.astype(np.float32)
        # Zero-center so lighting changes alone do not nominate a motion vector.
        shift, response = cv2.phaseCorrelate(before-before.mean(), after-after.mean(), taper)
        displacement = np.array(shift) * scale
        difference = cv2.absdiff(previous, current).mean()
        if difference > 33 and response < .38:
            cuts += 1
            offset[:] = 0
        elif response > .60 and np.max(np.abs(displacement)) <= 7:
            offset = np.clip(offset + displacement, -8, 8)
            accepted += int(np.linalg.norm(offset) > .5)
        if np.any(offset):
            transform = np.float32([[1, 0, offset[0]], [0, 1, offset[1]]])
            frame = cv2.warpAffine(frame.astype(np.float32), transform, (w, h),
                flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REFLECT_101)
        aligned.append(frame)
        previous = current
    return aligned, accepted, cuts
