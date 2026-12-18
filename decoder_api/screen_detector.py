"""Locate a display in an EXIF-oriented RGB photograph using OpenCV."""

from dataclasses import dataclass
from itertools import product

import cv2
import numpy as np


@dataclass(frozen=True)
class DetectedScreenQuad:
    points: list[list[float]]
    target_size: tuple[int, int]


def _order(points: np.ndarray) -> np.ndarray:
    center = points.mean(axis=0)
    angle = np.arctan2(points[:, 1] - center[1], points[:, 0] - center[0])
    clockwise = points[np.argsort(angle)]
    return np.roll(clockwise, -int(np.argmin(clockwise.sum(axis=1))), axis=0)


def _screen_shape(points: np.ndarray) -> tuple[float, float] | None:
    edges = np.roll(points, -1, axis=0) - points
    lengths = np.linalg.norm(edges, axis=1)
    if lengths.min() < 10:
        return None
    unit = edges / lengths[:, None]
    cosine = np.sum(-unit * np.roll(unit, 1, axis=0), axis=1)
    skew = float(np.max(np.abs(cosine)))
    aspect = float((lengths[0] + lengths[2]) / (lengths[1] + lengths[3]))
    opposing = np.minimum(lengths[:2], lengths[2:]) / np.maximum(lengths[:2], lengths[2:])
    if skew > np.cos(np.deg2rad(62)) or opposing.min() < .72 or not 1.15 <= aspect <= 2.4:
        return None
    return aspect, skew


def screen_target_size(quad: np.ndarray, aspect: float | None = None) -> tuple[int, int]:
    """Use the observed glass span for rectification, with a bounded minimum raster."""
    top, right, bottom, left = np.linalg.norm(quad - np.roll(quad, -1, axis=0), axis=1)
    if aspect is None:
        aspect = float((top + bottom) / (right + left))
    # Strong yaw shortens the horizontal span while preserving vertical resolution.
    if 1.15 <= aspect < 1.45 and min(left, right) < .87 * max(left, right):
        width = int(np.clip(round((left + right) * .8 / 128) * 128, 1024, 1920))
        return width, round(width / 1.6)
    standard = min((16 / 9, 16 / 10), key=lambda ratio: abs(ratio - aspect))
    # Preserve nearly frontal 3:2 panels. Foreshortening can compress
    # a 16:10 display below 1.48 when photographed off-axis.
    if abs(aspect - 1.5) < .025:
        standard = 1.5
    if abs(standard / aspect - 1) <= .095:
        aspect = standard
    width = int(np.clip(round(max(top, bottom) / 128) * 128, 1024, 1920))
    height = int(np.clip(round(width / aspect), 512, 1920))
    if height == 512 and aspect > width / height:
        width = min(1920, round(height * aspect))
    return width, height


def _close_up_boundary(edges: np.ndarray, quad: np.ndarray) -> bool:
    """Recognize strong outer-screen evidence beyond a small interior candidate."""
    h, w = edges.shape
    footprint = cv2.contourArea(quad) / (w * h)
    if footprint >= .64:
        return False
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, 35, minLineLength=round(.44*h),
                           maxLineGap=round(.08*h))
    if lines is None:
        return False
    sides = set()
    outside = set()
    upright_extents = {}
    top_left, top_right, bottom_right, bottom_left = quad

    def coordinate(point, start, end, axis):
        other = 1 - axis
        fraction = np.clip((point - start[other]) / (end[other] - start[other]), 0, 1)
        return start[axis] + fraction * (end[axis] - start[axis])

    for x1, y1, x2, y2 in lines.reshape(-1, 4):
        dx, dy = abs(x2-x1), abs(y2-y1)
        x, y = (x1+x2) / 2, (y1+y2) / 2
        if dx > .58*w and dy < .17*dx:
            if ((y < .16*h and coordinate(x, top_left, top_right, 1) - y > .03*h)
                    or (y > .84*h and y - coordinate(x, bottom_left, bottom_right, 1) > .03*h)):
                sides.add('horizontal')
        if dy > .52*h and dx < .17*dy:
            left = coordinate(y, top_left, bottom_left, 0)
            right = coordinate(y, top_right, bottom_right, 0)
            side = 'left' if x < .16*w else 'right' if x > .84*w else None
            if side:
                sides.add(side)
                if (left - x if side == 'left' else x - right) > .025*w:
                    outside.add(side)
                top, bottom = sorted((y1 / h, y2 / h))
                if top < .14:
                    upright_extents[side] = max(bottom, upright_extents.get(side, 0))
    clipped_bottom = len(upright_extents) == 2 and max(upright_extents.values()) > .91
    return (len(sides) == 3 or clipped_bottom) and (footprint < .40 or len(outside) == 2)


def _bezel_edge(view: np.ndarray, fraction: float) -> tuple[float, float]:
    """Fit one inward-facing glass edge across independent bezel strips."""
    depth, width = view.shape
    limit = int(depth * fraction)
    strip_edges = np.linspace(.08, .92, 9)
    observations = []
    for start, end in zip(strip_edges[:-1], strip_edges[1:]):
        strip = view[:limit + 9, int(start * width):int(end * width)].astype(np.float32)
        profile = np.median(strip, axis=1)
        bezel = float(np.median(profile[:3]))
        best = None
        local_gradient = np.convolve(np.diff(profile), [.25, .5, .25], mode='same')
        for position in range(2, limit + 1):
            outer = profile[max(0, position - 5):position - 1]
            inner = profile[position + 1:position + 6]
            jump = float(inner.mean() - outer.mean())
            if (jump >= 8 and outer.mean() <= 58 and outer.std() <= 7
                    and np.percentile(profile[:position - 1], 85) <= bezel + 13):
                edge_strength = float(local_gradient[position - 1]) + .1 * jump
                if best is None or edge_strength > best[0]:
                    best = edge_strength, position, jump
        if best is not None:
            observations.append(((start + end) / 2, best[1], best[2]))
    if len(observations) < 5:
        return 0., 0.
    samples = np.asarray(observations)
    x, y, strength = samples.T
    if np.ptp(x) < .47:
        return 0., 0.
    slope, offset = np.polyfit(x, y, 1, w=np.sqrt(strength))
    if np.median(np.abs(slope * x + offset - y)) > 3.5 or abs(slope) > depth * .10:
        return 0., 0.
    return tuple(np.clip([offset, offset + slope], 0, limit))


def _inset_line(view: np.ndarray, fraction: float) -> tuple[float, float]:
    """Find a continuous near-parallel glass edge inside a dark or gray bezel."""
    depth, width = view.shape
    limit = round(depth * fraction)
    section = np.ascontiguousarray(view[:limit + 2])
    edges = cv2.Canny(section, 18, 45)
    lines = cv2.HoughLinesP(edges, 1, np.pi/360, 38,
                           minLineLength=round(.38*width), maxLineGap=round(.07*width))
    if lines is None:
        return 0., 0.
    support = cv2.dilate(edges, np.ones((5, 3), np.uint8))
    samples = np.linspace(.07, .93, 64) * (width - 1)
    best = None
    for x0, y0, x1, y1 in lines.reshape(-1, 4):
        if x0 == x1:
            continue
        slope = (y1 - y0) / (x1 - x0)
        ends = (y0 - slope*x0, y0 + slope*(width - 1 - x0))
        if min(ends) < 1 or max(ends) > limit:
            continue
        y = np.rint(ends[0] + slope*samples).astype(int)
        x = np.rint(samples).astype(int)
        coverage = (support[y, x] > 0).mean()
        delta = np.abs(section[np.maximum(y-3, 0), x].astype(float) -
                       section[np.minimum(y+3, len(section)-1), x])
        contrast = float(np.median(delta))
        if coverage < .62 or contrast < 9:
            continue
        score = coverage * min(contrast, 55) + .08 * abs(x1-x0)
        if best is None or score > best[0]:
            best = score, ends
    return (0., 0.) if best is None else best[1]


def refine_active_display_quad(gray: np.ndarray, lid: np.ndarray, *, line_outline: bool = False) -> np.ndarray:
    """Find positive brightness steps into the active glass after rectifying the lid."""
    width, height = 400, 250
    xmax, ymax = width - 1, height - 1
    rectangle = np.float32([[0, 0], [xmax, 0], [xmax, ymax], [0, ymax]])
    transform = cv2.getPerspectiveTransform(lid.astype(np.float32), rectangle)
    view = cv2.warpPerspective(gray, transform, (width, height))
    def edge(section, limit):
        shift = _bezel_edge(section, limit)
        return _inset_line(section, limit) if line_outline and max(shift) == 0 else shift

    top = edge(view, .08)
    bottom = edge(view[::-1], .18)
    left = edge(view.T, .08)
    right = edge(view.T[::-1], .08)
    edges = (
        ((0, top[0]), (xmax, top[1])),
        ((xmax - right[0], 0), (xmax - right[1], ymax)),
        ((0, ymax - bottom[0]), (xmax, ymax - bottom[1])),
        ((left[0], 0), (left[1], ymax)),
    )
    lines = [np.cross((*a, 1), (*b, 1)) for a, b in edges]
    intersections = np.stack([np.cross(lines[i - 1], lines[i]) for i in range(4)])
    if np.any(np.abs(intersections[:, 2]) < 1e-6):
        return lid
    inner = np.float32(intersections[:, :2] / intersections[:, 2:])
    if cv2.contourArea(inner) < .65 * xmax * ymax:
        return lid
    refined = cv2.perspectiveTransform(inner[None], np.linalg.inv(transform))[0]
    return refined if _screen_shape(refined) is not None else lid


def _line_quad(thumbnail: np.ndarray, gray: np.ndarray, *, weak_horizontal: bool = False,
               prefer_display_aspect: bool = False) -> np.ndarray | None:
    """Close an open display outline by intersecting independently supported edges."""
    h, w = gray.shape
    response = cv2.Canny(gray, 22, 65)
    for channel in cv2.split(thumbnail):
        response |= cv2.Canny(cv2.GaussianBlur(channel, (5, 5), 0), 28, 80)
    lines = cv2.HoughLinesP(response, 1, np.pi / 360, 42,
                           minLineLength=round(min(h, w) * .21), maxLineGap=round(min(h, w) * .055))
    segments = [] if lines is None else list(lines.reshape(-1, 4))
    if weak_horizontal:
        horizontal = cv2.Canny(cv2.GaussianBlur(gray, (13, 3), 0), 12, 38)
        extra = cv2.HoughLinesP(horizontal, 1, np.pi / 360, 32,
                                minLineLength=round(.21*w), maxLineGap=round(.035*w))
        if extra is not None:
            for x1, y1, x2, y2 in extra.reshape(-1, 4):
                if abs(y2 - y1) < .12 * abs(x2 - x1) and (max(y1, y2) < .3*h or min(y1, y2) > .65*h):
                    segments.append((x1, y1, x2, y2))
        response |= horizontal
    groups = ([], [], [], [])
    for x1, y1, x2, y2 in segments:
        dx, dy = float(x2 - x1), float(y2 - y1)
        if abs(dy) < .62 * abs(dx):
            position = y1 + dy * (w / 2 - x1) / dx
            group = 0 if position < h / 2 else 2
        elif abs(dx) < .62 * abs(dy):
            position = x1 + dx * (h / 2 - y1) / dy
            group = 3 if position < w / 2 else 1
        else:
            continue
        groups[group].append((float(np.hypot(dx, dy)), position,
                              np.cross((x1, y1, 1), (x2, y2, 1))))
    candidates = []
    for index, group in enumerate(groups):
        selected = []
        extra_horizontal = (weak_horizontal or prefer_display_aspect) and index in (0, 2)
        separation = max(4, .015*h) if extra_horizontal else 4
        for _, position, line in sorted(group, key=lambda item: -item[0]):
            if all(abs(position - other) > separation for other, _ in selected):
                selected.append((position, line))
            if len(selected) == (8 if extra_horizontal else 5):
                break
        candidates.append([line for _, line in selected])
    supported = cv2.dilate(response, np.ones((5, 5), np.uint8))
    t = np.linspace(.04, .96, 40)[None, :, None]
    best = None
    for sides in product(*candidates):
        corners = np.cross(np.roll(sides, 1, axis=0), sides)
        if np.any(np.abs(corners[:, 2]) < 1e-4):
            continue
        quad = np.float32(corners[:, :2] / corners[:, 2:])
        if np.any(quad < 1) or np.any(quad > [w - 2, h - 2]):
            continue
        shape = _screen_shape(quad)
        area = cv2.contourArea(quad) / (w * h)
        if shape is None or not .17 <= area <= .92:
            continue
        samples = quad[:, None] + t * (np.roll(quad, -1, axis=0) - quad)[:, None]
        x, y = np.rint(samples).astype(int).transpose(2, 0, 1)
        edge_support = (supported[y, x] > 0).mean(1)
        if edge_support.min() < .42:
            continue
        aspect, skew = shape
        aspect_cost = (1.7 * abs(np.log(aspect / 1.65)) if prefer_display_aspect or weak_horizontal
                       else .15 * abs(aspect - 1.65))
        score = edge_support.mean() + .45 * edge_support.min() + .75 * area - .35 * skew - aspect_cost
        if best is None or score > best[0]:
            best = score, quad
    return None if best is None else best[1]


def _dark_glass_quad(rgb: np.ndarray, outline: np.ndarray) -> np.ndarray | None:
    """Fit four glass edges through weak bezel steps and disagreeing strips."""
    height, width = rgb.shape[:2]
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    core = outline.mean(0) + .78 * (outline - outline.mean(0))
    mask = cv2.fillConvexPoly(np.zeros_like(gray), np.rint(core).astype(np.int32), 1)
    if np.percentile(gray[mask != 0], 60) > 121:
        return None
    radius = round(.045 * min(width, height))
    t = np.linspace(.06, .94, 72)
    offsets = np.arange(-radius, radius + 1)
    end_offsets = np.arange(-radius + 2, radius - 1)
    guesses = np.rint((1 - t) * end_offsets[:, None, None] + t * end_offsets[None, :, None]).astype(int)
    rows = np.arange(len(t))
    lines = []
    for start, end in zip(outline, np.roll(outline, -1, axis=0)):
        tangent = end - start
        normal = np.array([-tangent[1], tangent[0]]) / np.linalg.norm(tangent)
        rays = start + t[:, None, None] * tangent + offsets[None, :, None] * normal
        strips = cv2.remap(rgb, rays[:, :, 0].astype(np.float32), rays[:, :, 1].astype(np.float32),
                           cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
        luma = strips @ np.float32([.299, .587, .114])
        chroma = strips[:, :, 2] - luma
        luma = cv2.GaussianBlur(luma, (5, 1), 0)
        chroma = cv2.GaussianBlur(chroma, (5, 1), 0)
        step = np.clip(luma[:, 4:] - luma[:, :-4], 0, 12) + 1.5 * (chroma[:, 4:] - chroma[:, :-4])
        step = np.where((luma[:, :-4] < 76) & (luma[:, 4:] < 145), step, 0)
        scores = np.clip(step[rows, guesses + radius - 2], 0, 24)
        support = (scores > 5).mean(-1)
        rank = scores.mean(-1) + 10 * support
        i, j = np.unravel_index(rank.argmax(), rank.shape)
        if support[i, j] < .61:
            return None
        # Refine integer-offset endpoints from locally supported edge centers.
        expected = guesses[i, j]
        local = np.clip(expected[:, None] + np.arange(-2, 3), end_offsets[0], end_offsets[-1])
        contrast = step[rows[:, None], local + radius - 2]
        peak = contrast.argmax(1)
        trusted = contrast[rows, peak] > 5
        slope, shift = np.polyfit(t[trusted], local[rows, peak][trusted], 1)
        lines.append(np.cross([*(start + shift * normal), 1], [*(end + (shift + slope) * normal), 1]))
    intersections = np.cross(np.roll(lines, 1, axis=0), lines)
    if np.any(np.abs(intersections[:, 2]) < 1e-5):
        return None
    quad = np.float32(intersections[:, :2] / intersections[:, 2:])
    if (np.any(quad < 1) or np.any(quad > [width - 2, height - 2]) or _screen_shape(quad) is None
            or not .88 <= cv2.contourArea(quad) / cv2.contourArea(outline) <= 1.20):
        return None
    return quad


def detect_screen_quad(rgb_uint8: np.ndarray, *, trim_bezel: bool = True) -> DetectedScreenQuad | None:
    """Rank bright faces and closed bezel boundaries, regardless of polarity."""
    height, width = rgb_uint8.shape[:2]
    if min(height, width) < 64:
        return None
    factor = min(1.0, 720 / max(height, width))
    thumbnail = cv2.resize(rgb_uint8, None, fx=factor, fy=factor, interpolation=cv2.INTER_AREA)
    gray = cv2.GaussianBlur(cv2.cvtColor(thumbnail, cv2.COLOR_RGB2GRAY), (5, 5), 0)
    h, w = gray.shape
    _, bright = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    maps = (bright, cv2.bitwise_not(bright), cv2.Canny(gray, 22, 65), cv2.Canny(gray, 48, 135))
    edges = cv2.dilate(maps[2], np.ones((3, 3), np.uint8))
    best = None
    for mask in maps:
        closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(closed, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            area = abs(cv2.contourArea(contour)) / (w * h)
            if not .12 <= area <= .92:
                continue
            perimeter = cv2.arcLength(contour, True)
            for tolerance in (.012, .022, .035):
                corners = cv2.approxPolyDP(contour, tolerance * perimeter, True)
                if len(corners) != 4 or not cv2.isContourConvex(corners):
                    continue
                quad = _order(corners.reshape(4, 2).astype(np.float32))
                shape = _screen_shape(quad)
                if shape is None or np.any(quad < 2) or np.any(quad > [w - 3, h - 3]):
                    continue
                aspect, skew = shape
                boundary = np.linspace(0, 1, 40)[None, :, None] * (np.roll(quad, -1, axis=0) - quad)[:, None] + quad[:, None]
                x, y = np.rint(boundary).astype(int).transpose(2, 0, 1)
                support = float((edges[y, x] > 0).mean())
                score = 1.25 * area + .55 * support - .25 * skew - .16 * abs(aspect - 1.65)
                if support >= .26 and (best is None or score > best[0]):
                    best = score, quad, aspect
    quad = best[1] if best is not None else None
    line_outline = False
    if quad is None or cv2.contourArea(quad) < .50 * w * h:
        outline = _line_quad(thumbnail, gray)
        if outline is None:
            outline = _line_quad(thumbnail, gray, weak_horizontal=True)
        elif _screen_shape(outline)[0] < 1.42 and outline[2:, 1].mean() > .91*h:
            # A laptop base can close the outer lines well below the glass.
            # A short, well-supported display outline can share the same top.
            display = _line_quad(thumbnail, gray, prefer_display_aspect=True)
            if (display is not None and _screen_shape(display)[0] >= 1.48
                    and np.max(np.abs(display[:2] - outline[:2]) / [w, h]) < .05):
                outline = display
        if outline is not None and (quad is None or cv2.contourArea(outline) > 1.35 * cv2.contourArea(quad)):
            quad, line_outline = outline, True
    if quad is None:
        opponent = thumbnail[:, :, 2].astype(np.float32) - gray
        enhanced = np.clip(96 + 4 * opponent, 0, 255).astype(np.uint8)
        outline = _line_quad(thumbnail, cv2.GaussianBlur(enhanced, (5, 5), 0), weak_horizontal=True,
                             prefer_display_aspect=True)
        quad = None if outline is None else _dark_glass_quad(thumbnail, outline)
        if quad is None or _close_up_boundary(maps[2], quad):
            return None
        shape = _screen_shape(quad)
        normalized = quad / [w - 1, h - 1]
        return DetectedScreenQuad(normalized.tolist(), screen_target_size(normalized * [width - 1, height - 1],
                                                                           shape[0]))
    if _close_up_boundary(maps[2], quad):
        return None
    if trim_bezel:
        inset = refine_active_display_quad(gray, quad, line_outline=line_outline)
        # A supported deep inset can be the display edge above a laptop's
        # thick chin. Keep it ahead of the near-outline dark-edge fit.
        if cv2.contourArea(inset) >= .90 * cv2.contourArea(quad):
            dark_glass = _dark_glass_quad(thumbnail, quad)
            if dark_glass is not None:
                inset = dark_glass
        quad = inset
    aspect, _ = _screen_shape(quad)
    normalized = quad / [w - 1, h - 1]
    return DetectedScreenQuad(normalized.tolist(), screen_target_size(normalized * [width - 1, height - 1], aspect))
