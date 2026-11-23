"""Capture-only projective registration using the repeated optical pilot."""

from itertools import combinations

import cv2
import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F

from .geometry import factor_intrinsic_homography, transform_points
from .pilot_lock import matrix_parameters, parameter_matrix


def _translation(offset: Tensor) -> Tensor:
    matrix = torch.eye(3, device=offset.device, dtype=offset.dtype).expand(*offset.shape[:-1], 3, 3).clone()
    matrix[..., :2, 2] = offset
    return matrix


def perturb_anchored(homography: Tensor, size: tuple[int, int], radius: float) -> Tensor:
    """Perturb the six intrinsic parameters around the capture center."""
    height, width = size
    offset = homography.new_tensor([(width - 256) / 2, (height - 256) / 2])
    intrinsic, _ = factor_intrinsic_homography(_translation(-offset) @ homography)
    parameters = matrix_parameters(intrinsic)
    basis = torch.eye(6, dtype=homography.dtype, device=homography.device)
    directions = torch.cat((basis, -basis))
    return _translation(offset) @ parameter_matrix(parameters + radius * directions) @ _translation(-offset)


def unwarp_capture_tiles(image: Tensor, homography: Tensor) -> tuple[Tensor, Tensor]:
    """Sample all visible source pixels once on a period-aligned canvas."""
    height, width = image.shape[-2:]
    size = image.new_tensor([width, height])
    corners = image.new_tensor([[0, 0], [width-1, 0], [width-1, height-1], [0, height-1]])
    inverse = torch.linalg.inv(homography)
    denominator = corners @ inverse[0, 2, :2] + inverse[0, 2, 2]
    if bool((denominator.min() <= 0) & (denominator.max() >= 0)):
        raise ValueError("capture homography crosses the projective pole")
    corners = transform_points(inverse, corners)[0]
    # A hypothesis crossing the projective pole has no finite screen footprint.
    bounds = (corners.amin(0), corners.amax(0))
    if not bool(torch.isfinite(corners).all()) or bool(((bounds[1] - bounds[0]) > 4 * size).any()):
        raise ValueError("capture homography has an unbounded source footprint")
    low = (bounds[0] / 256).floor().long() * 256
    high = (bounds[1] / 256).floor().long() * 256 + 256
    x0, y0 = low.tolist()
    x1, y1 = high.tolist()
    y, x = torch.meshgrid(torch.arange(y0, y1, device=image.device, dtype=image.dtype),
                          torch.arange(x0, x1, device=image.device, dtype=image.dtype), indexing="ij")
    points = torch.stack((x, y), dim=-1).flatten(0, 1)
    capture_points = transform_points(homography, points)
    grid = (2 * (capture_points + .5) / size - 1).reshape(1, y1-y0, x1-x0, 2)
    rectified = F.grid_sample(image, grid, padding_mode="border", align_corners=False)
    visible = F.grid_sample(torch.ones_like(image[:, :1]), grid, padding_mode="zeros", align_corners=False)

    def tiles(canvas: Tensor) -> Tensor:
        return canvas[0].unfold(1, 256, 256).unfold(2, 256, 256).permute(1, 2, 0, 3, 4).flatten(0, 1)

    masks = tiles((visible >= .999).to(image.dtype))
    keep = masks.flatten(1).any(1)
    return tiles(rectified)[keep], masks[keep]


def phase_geometry_seeds(local: Tensor, origins: Tensor, lags: Tensor, quality: Tensor,
                         global_seeds: Tensor, height: int, width: int) -> Tensor:
    """Lift consistent local pilot phases into additional global geometry seeds."""
    best = quality.argmax()
    tile_center = origins + 127.5
    predicted_anchors = transform_points(torch.linalg.inv(global_seeds), tile_center)
    relative = predicted_anchors - predicted_anchors[:, best:best+1]
    phase_delta = lags[best] - lags
    anchors = predicted_anchors[:, best:best+1] + phase_delta + 256 * ((relative - phase_delta) / 256).round()
    offsets = local.new_tensor([[0, 0], [-54, -54], [54, -54], [54, 54], [-54, 54]])
    center = local.new_tensor([(width - 1) / 2, (height - 1) / 2])
    target = (origins[:, None] + transform_points(local, offsets + 127.5) - center) / 127.5
    source = (anchors[:, :, None] + offsets - center) / 127.5
    subsets = [pair for pair in combinations(range(len(local)), 2)
               if float(quality[list(pair)].min()) >= 4.5]
    if not subsets:
        return local[:0]
    subsets.append(tuple(range(len(local))))
    fits = []
    for subset in subsets:
        x, y = source[:, list(subset)].flatten(1, 2).unbind(-1)
        u, v = target[list(subset)].flatten(0, 1).unbind(-1)
        u, v = u.expand_as(x), v.expand_as(y)
        zero, one = torch.zeros_like(x), torch.ones_like(x)
        rows_x = torch.stack((x, y, one, zero, zero, zero, -u*x, -u*y), dim=-1)
        rows_y = torch.stack((zero, zero, zero, x, y, one, -v*x, -v*y), dim=-1)
        weights = ((quality[list(subset)] - 3.8).clamp_min(.1)[:, None] * local.new_tensor([2., 1., 1., 1., 1.])).flatten()
        design = torch.cat((rows_x, rows_y), dim=1) * weights.repeat(2)[None, :, None]
        rhs = torch.cat((u, v), dim=1) * weights.repeat(2)[None]
        fit = torch.linalg.lstsq(design, rhs.unsqueeze(-1)).solution[..., 0]
        fits.append(torch.cat((fit, torch.ones_like(fit[:, :1])), dim=1).reshape(-1, 3, 3))
    normalize = _translation(-center)
    normalize[:2] /= 127.5
    world = torch.linalg.inv(normalize) @ torch.cat(fits) @ normalize
    valid = torch.isfinite(world).all((1, 2)) & (torch.linalg.det(world).abs() > .08)
    return world[valid]


def _vanishing_directions(segments: np.ndarray, width: int, height: int) -> tuple | None:
    segments = segments.reshape(-1, 2, 2).astype(np.float64)
    segments = (segments - [(width - 1) / 2, (height - 1) / 2]) / 127.5
    delta = segments[:, 1] - segments[:, 0]
    length = np.linalg.norm(delta, axis=1)
    horizontal = np.abs(delta[:, 0]) >= np.abs(delta[:, 1])
    lines = np.cross(np.pad(segments[:, 0], ((0, 0), (0, 1)), constant_values=1),
                     np.pad(segments[:, 1], ((0, 0), (0, 1)), constant_values=1))
    lines /= length[:, None].clip(min=1e-6)
    vanishing = []
    for axis, family in enumerate((horizontal, ~horizontal)):
        indices = np.flatnonzero(family & (length > .19))
        if len(indices) < 3:
            return None
        order = indices[np.argsort(length[indices])[-80:]]
        coefficient = lines[order][:, [1-axis, 2]]
        target = -lines[order, axis]
        strength = length[order] ** 1.6
        first, second = np.triu_indices(len(order), k=1)
        a, b = coefficient[first].T
        c, d = coefficient[second].T
        determinant = a*d - b*c
        supported = np.abs(determinant) > .08
        a, b, c, d = (values[supported] for values in (a, b, c, d))
        x, y = target[first[supported]], target[second[supported]]
        determinant = determinant[supported]
        candidates = np.stack(((x*d - b*y)/determinant, (a*y - x*c)/determinant), axis=1)
        affine = np.stack((target / coefficient[:, 0], np.zeros_like(target)), axis=1)
        candidates = np.concatenate((candidates, affine))
        plausible = (np.abs(candidates[:, 0]) < .85) & (np.abs(candidates[:, 1]) < .13)
        candidates = candidates[plausible]
        if not len(candidates):
            return None
        residual = np.abs(candidates @ coefficient.T - target)
        support = np.exp(-.5 * (residual / .027) ** 2) @ strength
        solution = candidates[support.argmax()]
        for _ in range(5):
            residual = np.abs(coefficient @ solution - target)
            weight = np.sqrt(strength / (1 + (residual / .023) ** 4))
            solution = np.linalg.lstsq(coefficient * weight[:, None], target * weight, rcond=None)[0]
        if abs(solution[0]) > .9 or abs(solution[1]) > .16:
            return None
        vanishing.append(solution)
    return tuple(vanishing)


def ui_geometry_seeds(image: Tensor) -> tuple[Tensor, Tensor]:
    """Estimate vanishing directions from horizontal and vertical screen edges."""
    height, width = image.shape[-2:]
    pixels = (image[0].mean(0) * 255).to(torch.uint8).cpu().numpy()
    smoothed = cv2.GaussianBlur(pixels, (5, 5), 1.1)
    edges = cv2.Canny(smoothed, 12, 34)
    hough = cv2.HoughLinesP(edges, 1, np.pi / 360, 24, minLineLength=40, maxLineGap=10)
    lsd = cv2.createLineSegmentDetector()
    segments = (hough, lsd.detect(smoothed)[0],
                lsd.detect(cv2.createCLAHE(clipLimit=2.).apply(smoothed))[0])
    scale = torch.arange(.74, 1.43, .028, device=image.device, dtype=image.dtype)
    sx, sy = torch.cartesian_prod(scale, scale).unbind(-1)
    plausible = (sx - sy).abs() < .17
    sx, sy = sx[plausible], sy[plausible]
    offsets = image.new_tensor([[0, 0, 0, 0, 0, 0], [0, 0, 0, 0, -3, 0], [0, 0, 0, 0, 3, 0],
                                [0, 0, 0, 0, 0, -3], [0, 0, 0, 0, 0, 3]])
    starts, compact = [], []
    for lines in segments:
        fit = _vanishing_directions(lines, width, height) if lines is not None else None
        if fit is None:
            continue
        (yx, px), (xy, py) = fit
        base = 127.5 * torch.stack((sx-1, sy*xy, sx*yx, sy-1, sx*px, sy*py), dim=1)
        starts.append((base[:, None] + offsets).flatten(0, 1))
        aspect = sx * np.hypot(1, yx) - sy * np.hypot(1, xy)
        compact.append(base[aspect.abs() < 9 / 127.5])
    empty = image.new_empty(0, 6)
    return (torch.cat(starts), torch.cat(compact)) if starts else (empty, empty)


def _wide_parameters(field: Tensor, *, dense: bool = False) -> Tensor:
    """Structured roll, scale and screen-tilt hypotheses."""
    roll = torch.linspace(-25, 25, 15 if dense else 9, device=field.device, dtype=field.dtype)
    if dense:
        scale = torch.linspace(.80, 1.36, 13, device=field.device, dtype=field.dtype)
        tilt = field.new_tensor([-.40, -.20, 0, .20, .40])
        roll, scale, pitch, yaw = torch.cartesian_prod(roll, scale, tilt, tilt).T
        roll = torch.deg2rad(roll)
    else:
        scale = field.new_tensor([.78, .86, .94, 1.02, 1.10, 1.18, 1.25])
        roll, scale, shape = torch.cartesian_prod(roll, scale, field.new_tensor([-1, 0, 1])).T
        roll = torch.deg2rad(roll)
        pitch = shape * .24
        yaw = shape * torch.where(roll >= 0, -.28, .28)
    cp, sp, cy, sy, cr, sr = pitch.cos(), pitch.sin(), yaw.cos(), yaw.sin(), roll.cos(), roll.sin()
    focal = 3.5 * max(field.shape[-2:]) / 2
    return 127.5 * torch.stack((scale*cr*cy-1, scale*(cr*sy*sp-sr*cp),
                                scale*sr*cy, scale*(sr*sy*sp+cr*cp)-1,
                                -sy*127.5/focal, cy*sp*127.5/focal), dim=1)


def _distinct_starts(parameters: Tensor, scores: Tensor, count: int, radius: float) -> Tensor:
    """Retain separate basins when the best grid point has a cluster of neighbors."""
    chosen = []
    for _ in range(min(count, len(parameters))):
        best = parameters[scores.argmax()]
        chosen.append(best)
        scores = scores.masked_fill((parameters-best).norm(dim=1) < radius, -torch.inf)
    return torch.stack(chosen)


def paired_phase_map(spectrum: Tensor, pair_indices: Tensor, pair_phases: Tensor) -> Tensor:
    """Score phase agreement between the two frequencies of each data bit."""
    period = spectrum.shape[-1]
    ky, kx = pair_indices.unbind(-1)
    first, second = (spectrum[..., ky % period, kx % period] * pair_phases).unbind(-2)
    # Re(a) Re(b) contains the sum and difference harmonics of the pair.
    harmonics = torch.cat((first * second, first * second.conj()), dim=-1)
    sum_y = torch.cat((ky[0] + ky[1], ky[0] - ky[1]))
    sum_x = torch.cat((kx[0] + kx[1], kx[0] - kx[1]))
    indices = (sum_y % period) * period + sum_x % period
    wave = spectrum.new_zeros(*harmonics.shape[:-1], period * period)
    wave.scatter_add_(-1, indices.expand_as(harmonics), harmonics)
    correlation = torch.fft.ifft2(wave.unflatten(-1, (period, period))).real.flatten(-2)
    correlation = correlation - correlation.mean(-1, keepdim=True)
    return correlation / correlation.std(-1, keepdim=True).clamp_min(1e-6)


def folded_rgb_proposals(image: Tensor, weight: Tensor, parameters: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Low-resolution folded images used to score rectilinear geometry proposals."""
    size = image.new_tensor([image.shape[-1], image.shape[-2]])
    center_offset = (size - 256) / 2
    pose = _translation(center_offset) @ parameter_matrix(parameters)
    period = 128
    extent = 3 * period
    axis = torch.arange(extent, device=image.device, dtype=image.dtype) * 2 + 128.5 - extent
    y, x = torch.meshgrid(axis, axis, indexing="ij")
    points = torch.stack((x, y, torch.ones_like(x)), dim=-1).flatten(0, 1)
    projected = points @ pose.transpose(-1, -2)
    grid = 2 * (projected[..., :2] / projected[..., 2:].clamp_min(.1) + .5) / size - 1
    source = torch.cat((image * weight, weight), dim=1).expand(len(parameters), -1, -1, -1)
    sampled = F.grid_sample(source, grid.reshape(-1, extent, extent, 2), align_corners=False)
    folded = sampled.reshape(-1, 4, 3, period, 3, period).sum((2, 4))
    coverage = folded[:, 3:]
    pixels = F.interpolate(folded[:, :3] / coverage.clamp_min(.1), (256, 256), mode="bilinear", align_corners=False)
    mask = F.interpolate((coverage > .04).to(image.dtype), (256, 256), mode="nearest")
    return pose @ _translation(-center_offset), pixels, mask


@torch.no_grad()
def register_repeated_pilot(field: Tensor, matrices: Tensor, origins: Tensor, reference: Tensor,
                            extra_starts: Tensor, pair_indices: Tensor, pair_phases: Tensor,
                            *, wide: bool = False, dense: bool = False) -> Tensor:
    """Refine center-anchored geometry by the pilot on a folded source grid."""
    height, width = field.shape[-2:]
    center_offset = field.new_tensor([(width - 256) / 2, (height - 256) / 2])
    center = _translation(center_offset)
    inverse_center = _translation(-center_offset)
    intrinsic, _ = factor_intrinsic_homography(_translation(origins - center_offset) @ matrices)
    parameters = matrix_parameters(intrinsic).clamp(-86, 86)
    basis = torch.eye(6, device=field.device, dtype=field.dtype)
    zero = parameters.new_zeros(1, 6)
    directions = torch.cat((basis, -basis, zero))
    starts = torch.cat((parameters, zero, parameters.median(0).values[None],
                        (parameters[:, None] + 4 * directions).flatten(0, 1)))
    # Decimation preserves the pilot bandwidth. Re-score finalists at
    # twice the sampling resolution to reduce texture and sampling aliases.
    layouts = {}
    frequency = torch.arange(-24, 25, device=field.device)
    ref = reference[frequency[:, None] % 256, frequency % 256]
    for stride, side in ((4, 2), (4, 3), (2, 3)):
        period = 256 // stride
        n = side * period
        axis = torch.arange(n, device=field.device, dtype=field.dtype) * stride + 127.5 - stride * (n-1) / 2
        y, x = torch.meshgrid(axis, axis, indexing="ij")
        points = torch.stack((x, y, torch.ones_like(x)), dim=-1).flatten(0, 1)
        ref_small = torch.zeros((period, period), device=field.device, dtype=ref.dtype)
        ref_small[frequency[:, None] % period, frequency % period] = ref
        layouts[stride, side] = (period, n, points, ref_small)
    dims = field.new_tensor([width, height])
    ky, kx = ((pair_indices + 128) % 256 - 128).unbind(-1)
    noise_y, noise_x = torch.meshgrid(frequency, frequency, indexing="ij")
    annulus = (noise_x.square() + noise_y.square() >= 13 ** 2) & (noise_x.square() + noise_y.square() <= 19.5 ** 2)
    data_bins = torch.zeros((256, 256), dtype=torch.bool, device=field.device)
    data_bins[ky % 256, kx % 256] = True
    data_bins[-ky % 256, -kx % 256] = True
    vacant = annulus & ~data_bins[noise_y % 256, noise_x % 256] & (ref.abs() < 1e-6)
    noise_y, noise_x = noise_y[vacant], noise_x[vacant]

    def score(candidates: Tensor, *, coherent: bool = True, fine: bool = False) -> Tensor:
        values = []
        side = 3 if coherent else 2
        period, n, points, ref_small = layouts[2 if fine else 4, side]
        for params in candidates.split(12 if fine else 32):
            projected = points @ (center @ parameter_matrix(params)).transpose(-1, -2)
            xy = projected[..., :2] / projected[..., 2:].clamp_min(.15)
            grid = (2 * (xy + .5) / dims - 1).reshape(-1, n, n, 2)
            warped = F.grid_sample(field.expand(len(params), -1, -1, -1), grid, align_corners=False)
            tiles = warped.reshape(-1, field.shape[1], side, period, side, period)
            if coherent:
                fields = tiles.sum((2, 4))[:, :, None]
            else:
                fields = tiles.permute(0, 1, 2, 4, 3, 5).flatten(2, 3)
            spectrum = torch.fft.fft2(fields)
            magnitude = spectrum.abs()
            floor = magnitude[..., frequency[:, None] % period, frequency % period].flatten(-2).median(-1).values
            spectrum = spectrum / (magnitude + 2 * floor[..., None, None]).clamp_min(1e-5)
            correlation = torch.fft.ifft2(spectrum * ref_small.conj()).real
            pilot = correlation.flatten(-2)
            pilot_scale = pilot.std(-1, keepdim=True).clamp_min(1e-6)
            flattened = pilot / pilot_scale + .6 * paired_phase_map(spectrum, pair_indices, pair_phases)
            peak = flattened.argmax(-1)
            z = (pilot / pilot_scale).gather(-1, peak[..., None]).squeeze(-1)
            py, px = peak // period, peak % period
            top = flattened.gather(-1, peak[..., None]).squeeze(-1)

            def sample(y_index: Tensor, x_index: Tensor) -> Tensor:
                index = (y_index % period) * period + x_index % period
                return flattened.gather(-1, index[..., None]).squeeze(-1)

            left, right = sample(py, px-1), sample(py, px+1)
            up, down = sample(py-1, px), sample(py+1, px)
            dx = .5 * (right-left) / (2*top-right-left).clamp_min(1e-6)
            dy = .5 * (down-up) / (2*top-down-up).clamp_min(1e-6)
            angle = ((py+dy)[..., None, None]*ky + (px+dx)[..., None, None]*kx) * (2*torch.pi/period)
            aligned = spectrum[..., ky % period, kx % period] * torch.polar(torch.ones_like(angle), angle)
            products = (aligned * pair_phases).real.prod(-2)
            coherence = products.sum(-1) / products.norm(dim=-1).clamp_min(1e-6)
            vacant_power = spectrum[..., noise_y % period, noise_x % period].abs().square().mean(-1)
            data_power = aligned.abs().square().mean((-2, -1))
            contrast = ((data_power + .001)/(vacant_power + .001)).log().clamp(-1, 2)
            objective = z + .55 * coherence + .45 * contrast
            values.append(objective.amax((1, 2)) if coherent else objective.amax(1).mean(1))
        return torch.cat(values)

    def refine(active: Tensor, radii: tuple[float, ...], *, coherent: bool, steps: int, fine: bool = False) -> tuple[Tensor, Tensor]:
        for radius in radii:
            proposals = (active[:, None] + radius * directions).flatten(0, 1)
            values = score(proposals, coherent=coherent, fine=fine).reshape(len(active), -1)
            active = proposals.reshape(len(active), -1, 6)[torch.arange(len(active), device=field.device),
                                                            values.argmax(-1)]
        incumbent = active
        best_values = score(active, coherent=coherent, fine=fine)
        with torch.enable_grad():
            active = active.detach().requires_grad_()
            optimizer = torch.optim.Adam([active], lr=.23)
            for _ in range(steps):
                values = score(active, coherent=coherent, fine=fine)
                with torch.no_grad():
                    incumbent = torch.where((values > best_values)[:, None], active, incumbent)
                    best_values = torch.maximum(best_values, values)
                active.grad, = torch.autograd.grad(-values.sum(), active)
                optimizer.step()
        return incumbent, best_values

    if wide:
        grid = torch.cat((_wide_parameters(field, dense=dense), parameters))
        basin = _distinct_starts(grid, score(grid, coherent=False), 36 if dense else 18, 5)
        basin, _ = refine(basin, (5., 3.), coherent=False, steps=13)
        starts = torch.cat((starts, basin, extra_starts))
    values = score(starts)
    active = _distinct_starts(starts, values, 12 if dense else (8 if wide else 4), 4)
    active, values = refine(active, (3.5, 1.5, .75), coherent=True, steps=25 if wide else 18)
    # Keep distinct refined basins for the learned folded readout to assess.
    order = values.argsort(descending=True)
    best = active[order]
    if wide:
        polished, fine_scores = refine(best[:4], (1.5, .6), coherent=True, steps=12, fine=True)
        best = torch.cat((polished[fine_scores.argsort(descending=True)], best))
    return center @ parameter_matrix(best) @ inverse_center
