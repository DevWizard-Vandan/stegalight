"""Cinema quality, temporal recovery, and unified portal tests."""

import base64
import io
import json
import os
from pathlib import Path
import shutil
import subprocess

import cv2
import numpy as np
import torch
import pytest
from PIL import Image

from cinema_engine.jnd_mask import (
    TARGET_PSNR,
    apply_cinema_watermark,
    apply_hdr_pq_watermark,
    compute_jnd_mask,
    compute_studio_quality_metrics,
    linear_to_pq,
    pq_to_linear,
)
from cinema_engine import video_pipeline
from cinema_engine.video_io import h264_bytes
from cinema_engine.video_pipeline import render_cinematic_clip, simulate_camera, watermark_video_bytes
from cinema_engine.registration import stabilize_perimeter
from cinema_engine.temporal import micro_phase_offsets
from core_crypto_ecc.payload import machine_name_to_id
from decoder_api.screen_detector import detect_screen_quad
from decoder_api import scale_probe
from decoder_api.service import png_bytes, read_rgb_image
from tests.cinema_browser import browser_frame, emission_metrics, smooth_color_fixture
from tests.test_phase4 import client
from tests.test_phase6 import _thick_chin_room

THEATRE = {'user_id': 1024, 'machine_name': 'PVR-MUM-IMAX4', 'timestamp_min': 23014}


def _tile(client):
    response = client.get('/api/tile', params={**THEATRE, 'format': 'f32'})
    assert response.status_code == 200
    return np.frombuffer(response.content, dtype='<f4').reshape(256, 256, 3)


def test_cinema_jnd_imperceptibility_standards(client):
    frame = next(render_cinematic_clip(1)).astype(np.float32) / 255
    frame[35:120, :160] = [.018, .023, .030]
    original_mask = compute_jnd_mask(frame)
    np.testing.assert_allclose(compute_jnd_mask(torch.from_numpy(frame)).numpy(), original_mask, atol=5e-4)
    marked = apply_cinema_watermark(frame, _tile(client))
    quality = compute_studio_quality_metrics(frame, marked)
    assert quality['psnr_db'] >= 46 and quality['ssim'] >= .996, quality
    assert quality['mean_delta_e'] < 1 and quality['dark_flat_max_delta_255'] <= 1.5, quality
    dark = (frame.max(2) < .08) & (original_mask < .25)
    textured = original_mask > .90
    assert np.mean(np.square((marked - frame)[dark])) < np.mean(np.square((marked - frame)[textured]))


def test_hdr10_pq_transfer_roundtrip(client):
    luminance = np.concatenate(([0.], np.geomspace(.005 / 10000, 1, 500)))
    np.testing.assert_allclose(pq_to_linear(linear_to_pq(luminance)), luminance, rtol=1e-9, atol=1e-12)
    assert abs(float(linear_to_pq(.01)) - .50807842) < 1e-7
    frame = next(render_cinematic_clip(1, 640, 360)).astype(np.float32) / 255
    for depth in (10, 12):
        levels = (1 << depth) - 1
        codes = np.rint(linear_to_pq(frame * .4) * levels).astype(np.uint16)
        marked = apply_hdr_pq_watermark(codes, _tile(client), bit_depth=depth)
        assert marked.dtype == np.uint16 and int(marked.max()) <= levels
        mse = float(np.mean(np.square((marked.astype(float) - codes) / levels)))
        assert 0 < mse <= 10 ** (-48 / 10), mse


def test_temporal_camrip_video_recovery_at_studio_invisibility(client):
    clip = watermark_video_bytes(None, _tile(client), .38, seconds=1, camera=True)
    assert clip.quality['psnr_db'] >= 46
    response = client.post('/api/decode-video', files={'file': ('tilted.mp4', clip.content, 'video/mp4')})
    assert response.status_code == 200, response.text
    verdict = response.json()
    assert verdict['detected'], verdict['metrics']
    assert {key: verdict['payload'][key] for key in THEATRE} == THEATRE
    assert verdict['frames_sampled'] == 24 and verdict['frames_registered'] > 15
    assert verdict['frames_pooled'] == verdict['frames_accumulated'] >= 16
    assert verdict['payload']['preset'] == 'theatre'
    assert not verdict['single_frame_detected'] or verdict['single_frame_pilot_zscore'] < 5
    assert verdict['hamming_distance'] <= 4 and verdict['frames_accumulated'] >= 20
    assert verdict['crop_mode'] == 'auto_screen' and verdict['stabilized_frames'] >= 16
    assert verdict['temporal_snr_gain_db'] is not None and verdict['temporal_snr_gain_db'] > 0
    heatmap = Image.open(io.BytesIO(base64.b64decode(verdict['residual_heatmap_b64'])))
    assert heatmap.size == (256, 256)


def test_unmarked_videos_zero_false_positives(client):
    width, height = 640, 384
    for index in range(8):
        def frames():
            for j, frame in enumerate(render_cinematic_clip(16, width, height, seed=100 + index)):
                if index % 2:
                    frame = cv2.convertScaleAbs(frame, alpha=.72, beta=53)
                yield simulate_camera(frame, j * (1 + (index % 3))) if index >= 3 else frame

        data = h264_bytes(frames(), width, height, 24, crf=17 + index % 3)
        response = client.post('/api/decode-video', files={'file': (f'unmarked-{index}.mp4', data)})
        assert response.status_code == 200, response.text
        verdict = response.json()
        assert verdict['detected'] is False and verdict['payload'] is None, (index, verdict['metrics'])


def test_cinema_routes_and_unified_portal(client):
    assert 'Cinema mastering' in client.get('/cinema-demo').text
    assert '/cinema-demo' in client.get('/').text
    assert '.mov,.webm' in client.get('/verify-leak').text
    assert '/api/decode-video' in client.get('/static/verify.js').text
    assert client.get('/api/cinema/presets').json()['theatre']['machine_name'] == THEATRE['machine_name']
    assert client.post('/api/decode-video', files={'file': ('bad.mov', b'invalid')}).status_code == 422
    clip = client.post('/api/cinema/simulate-leak', data={'preset': 'theatre', 'strength': '.38', 'timestamp_min': 23014})
    assert clip.status_code == 200, clip.text[:500]
    data = clip.json()
    assert data['quality']['psnr_db'] >= 46
    assert base64.b64decode(data['clip_b64'])[4:8] == b'ftyp'
    assert data['verdict']['detected'], data['verdict']['metrics']


def _four_shots(width=960, height=540, per_shot=6):
    for shot in range(4):
        for frame in render_cinematic_clip(per_shot, width, height, seed=42 + 7 * shot):
            # Contrasting grades and independently moving city layouts make three hard cuts.
            if shot % 2:
                frame = frame[:, ::-1].copy()
            gain = np.float32(((.75, .90, 1.), (.92, .65, .71), (.64, .75, .92), (.96, .91, .70))[shot])
            yield np.rint(frame * gain).astype(np.uint8)


def _jittered(frames):
    rng = np.random.default_rng(304)
    for index, frame in enumerate(frames):
        image = simulate_camera(frame, index, bezel=True)
        height, width = image.shape[:2]
        x, y = rng.uniform(-4, 4, 2)
        yield cv2.warpAffine(image, np.float32([[1, 0, x], [0, 1, y]]), (width, height),
                             borderMode=cv2.BORDER_REFLECT_101)


@pytest.mark.parametrize('profile', ['studio', 'hybrid'])
def test_target_psnr_multicut_phone_video_and_hybrid_still(client, profile):
    tile = _tile(client)
    target = TARGET_PSNR[profile]
    frames = []
    for frame in _four_shots():
        original = frame.astype(np.float32) / 255
        marked = apply_cinema_watermark(original, tile, target_psnr=target)
        if len(frames) % 6 == 0:
            quality = compute_studio_quality_metrics(original, marked)
            if profile == 'studio':
                assert 44.5 <= quality['psnr_db'] <= 48.5, quality
                assert quality['ssim'] >= .995 and quality['mean_delta_e'] < .8, quality
            else:
                assert quality['psnr_db'] >= 41.5 and quality['ssim'] >= .992, quality
        frames.append(np.rint(marked * 255).astype(np.uint8))
    data = h264_bytes(_jittered(frames), 960, 540, 24)
    response = client.post('/api/decode-video', files={'file': ('multicut.mp4', data)})
    assert response.status_code == 200, response.text
    verdict = response.json()
    assert verdict['detected'], verdict['metrics']
    assert {key: verdict['payload'][key] for key in THEATRE} == THEATRE
    if profile == 'studio':
        assert verdict['hamming_distance'] <= 4 and verdict['frames_accumulated'] >= 16
    else:
        crop = frames[10][10:530, 52:916]
        ok, encoded = cv2.imencode('.jpg', cv2.cvtColor(crop, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 60])
        assert ok
        single = client.post('/api/decode', files={'file': ('crop.jpg', encoded.tobytes())}).json()
        assert single['detected'], single['metrics']
        assert {key: single['payload'][key] for key in THEATRE} == THEATRE


def test_micro_phase_lock_limits_and_subpixel_direction():
    rng = torch.Generator().manual_seed(17)
    original = torch.randn((1, 1, 256, 256), generator=rng)
    frequency = torch.fft.fftfreq(256)
    radius = torch.hypot(frequency[:, None], frequency[None, :])
    support = (radius > 1/20) & (radius < 1/11)
    displacements = torch.tensor([[0., 0.], [1.7, -2.3], [-1.7, 2.3], [-2.5, -.6], [2.5, .6]])
    phase = displacements[:, 0, None, None] * frequency + displacements[:, 1, None, None] * frequency[:, None]
    spectra = torch.fft.fft2(original) * torch.exp(-2j * torch.pi * phase[:, None])
    offsets, _ = micro_phase_offsets(spectra, support)
    assert float(offsets.abs().max()) <= 4
    torch.testing.assert_close(offsets, displacements, atol=.9, rtol=0)


def test_unmarked_multicut_containers(client, tmp_path):
    source = tmp_path / 'unmarked.mp4'
    source.write_bytes(h264_bytes(_jittered(_four_shots(640, 384, 3)), 640, 384, 24))
    for suffix, encoder in (('mp4', None), ('mov', 'copy'), ('webm', 'libvpx-vp9')):
        path = tmp_path / f'unmarked.{suffix}'
        if encoder:
            subprocess.run([shutil.which('ffmpeg'), '-v', 'error', '-i', str(source),
                            '-an', '-c:v', encoder, '-threads', '2', str(path)], check=True)
        response = client.post('/api/decode-video', files={'file': (path.name, path.read_bytes())})
        assert response.status_code == 200, response.text
        assert not response.json()['detected'], (suffix, response.json()['metrics'])


@pytest.mark.parametrize('profile', ['hybrid', 'studio'])
@pytest.mark.parametrize('fullscreen', [False, True], ids=['windowed', '2x-dpr'])
@pytest.mark.parametrize('tile_scale', [1, 2], ids=['fine', 'broadcast'])
def test_live_browser_tile_roundtrip(client, tmp_path, profile, fullscreen, tile_scale):
    fixture = smooth_color_fixture()
    if tile_scale == 2:
        fixture = cv2.resize(fixture, (1920, 1080))
        # Mix smooth midtones and fine detail above the carrier band. The detail's
        # DC average is zero in each 2x2 block on the decoder's canonical raster.
        y, x = np.ogrid[:1080, :1920]
        detail = np.where((x + y) % 2, 14, -14) * (x % 16 < 6)
        fixture = (fixture.astype(np.int16) + detail[..., None]).astype(np.uint8)
    marked, clean = browser_frame(client, fixture, profile, fullscreen, tmp_path/'chromium', tile_scale=tile_scale)
    metrics = emission_metrics(marked, clean, _tile(client), tile_scale=tile_scale)
    expected_size = [1920, 1080] if tile_scale == 2 else ([1000, 562] if fullscreen else [960, 540])
    assert metrics['size'] == expected_size
    assert metrics['periods'] == [256 * tile_scale] * 2
    assert metrics['correlation']['normal'] > .50
    assert max(abs(value) for key, value in metrics['correlation'].items() if key != 'normal') < .15
    assert abs(metrics['psnr'] - TARGET_PSNR[profile]) < .6
    verdict = client.app.state.service.decode_uploaded_image(marked)
    if tile_scale == 2:
        quality = compute_studio_quality_metrics(read_rgb_image(clean) / 255., read_rgb_image(marked) / 255.)
        print(profile, fullscreen, metrics, quality, verdict['metrics'])
        assert quality['ssim'] >= .993 and quality['mean_delta_e'] < .6, quality
    assert verdict['detected'] and verdict['metrics']['pilot_zscore'] >= (8.5 if tile_scale == 2 else 8), verdict['metrics']
    assert verdict['metrics']['hamming_distance'] == 0
    assert verdict['payload']['machine_id'] == machine_name_to_id(THEATRE['machine_name'])
    assert verdict['payload']['user_id'] == THEATRE['user_id']
    assert verdict['payload']['timestamp_min'] == THEATRE['timestamp_min']


def test_stationary_video_pools_without_motion_corrections(client):
    frame = next(render_cinematic_clip(1, 640, 384))
    data = h264_bytes((frame for _ in range(12)), 640, 384, 24)
    result = client.post('/api/decode-video', files={'file': ('stable.mp4', data)}).json()
    assert result['frames_sampled'] == 12
    assert result['frames_registered'] == 0
    assert result['frames_accumulated'] == result['frames_pooled'] == 12
    assert not result['detected'] and result['payload'] is None


def test_fullscreen_colorful_movie_quad_recovers_payload(client):
    frame = list(_four_shots(1024, 640, 2))[5]
    # Remove the letterbox and brighten the room-facing image to cover the active glass.
    picture = cv2.resize(frame[46:-46], (1024, 640)).astype(np.float32)/255
    picture = np.clip(picture * [1.4, 1.0, 1.1] + [.12, .07, .10], 0, 1)
    marked = apply_cinema_watermark(picture, _tile(client), target_psnr=39.5)
    room, expected = _thick_chin_room(np.rint(marked*255).astype(np.uint8))
    detected = detect_screen_quad(room)
    assert detected is not None
    np.testing.assert_allclose(detected.points, expected, atol=.023)
    result = client.post('/api/decode', files={'file': ('movie.png', png_bytes(room))}).json()
    assert result['crop_mode'] == 'auto_screen' and result['detected'], result['metrics']
    assert {key: result['payload'][key] for key in THEATRE} == THEATRE
    assert result['metrics']['estimated_tile_period_px'] is not None


def test_wide_folded_phase_recovers_shift_and_rejects_incoherent_frames():
    rng = torch.Generator().manual_seed(317)
    base = torch.randn(1, 1, 256, 256, generator=rng)
    f = torch.fft.fftfreq(256)
    support = (torch.hypot(f[:, None], f[None, :]) > .046) & (torch.hypot(f[:, None], f[None, :]) < .086)
    spectra = torch.fft.fft2(torch.cat((base.repeat(6, 1, 1, 1), torch.roll(base, (9, -10), (-2, -1)),
                                     torch.randn(1, 1, 256, 256, generator=rng))))
    offsets, agreement = micro_phase_offsets(spectra, support, radius=12)
    torch.testing.assert_close(offsets[-2], torch.tensor([-10., 9.]), atol=.8, rtol=0)
    assert agreement[-2] >= 4 and agreement[-1] == 0


def test_perimeter_tracking_survives_movie_cuts_without_screen_corners():
    rng = np.random.default_rng(104)
    room = cv2.GaussianBlur(rng.integers(25, 230, (384, 640, 3), dtype=np.uint8), (5, 5), 1.)
    frames = []
    for i, picture in enumerate(_four_shots(430, 244)):
        view = room.copy()
        view[70:-70, 105:-105] = picture
        x, y = (0., 0.) if i == 0 else rng.uniform(1.4, 5.6, 2)
        frames.append(cv2.warpAffine(view, np.float32([[1, 0, x], [0, 1, y]]), (640, 384),
                                     borderMode=cv2.BORDER_REFLECT_101))
    registered, count = stabilize_perimeter(frames)
    assert count > 15 and len(registered) > 15
    before = np.mean(np.abs(frames[-1][20:60].astype(float) - room[20:60]))
    after = np.mean(np.abs(registered[-1][20:60].astype(float) - room[20:60]))
    assert after < .7 * before


@pytest.mark.parametrize('marked', [True, False], ids=['marked', 'unmarked'])
def test_whatsapp_style_high_dpi_jpeg_remains_multitile(client, marked):
    raster = cv2.resize(smooth_color_fixture(), (2560, 1600)).astype(np.float32) / 255
    if marked:
        raster = apply_cinema_watermark(raster, _tile(client), target_psnr=39.5, tile_scale=1.)
    screen = cv2.resize(np.rint(raster * 255).astype(np.uint8), (1100, 688), interpolation=cv2.INTER_AREA)
    image = np.full((960, 1280, 3), [45, 39, 35], np.uint8)
    image[127:815, 90:1190] = screen
    quad = (np.float32([[90,127], [1189,127], [1189,814], [90,814]]) / [1279,959]).tolist()
    ok, jpeg = cv2.imencode('.jpg', cv2.cvtColor(image, cv2.COLOR_RGB2BGR),
                            [cv2.IMWRITE_JPEG_QUALITY, 60])
    assert ok
    answer = client.post('/api/decode', data={'quad_points': json.dumps(quad)},
                         files={'file': ('forward.jpg', jpeg.tobytes())}).json()
    assert answer['metrics']['decoder_mode'] == 'multi-tile'
    assert answer['detected'] == marked, answer['metrics']
    if marked:
        assert {key: answer['payload'][key] for key in THEATRE} == THEATRE
        assert answer['metrics']['matched_scale'] > 2.
        assert 95 <= answer['metrics']['estimated_tile_period_px'] <= 120


@pytest.mark.parametrize('marked', [True, False], ids=['marked', 'unmarked'])
def test_whatsapp_style_480p_h264_pools_registered_frames(client, tmp_path, marked, monkeypatch):
    rng = np.random.default_rng(177)
    target = tmp_path / 'forward.mp4'
    tiles = _tile(client) if marked else None
    quad = np.float32([[.052, .078], [.938, .078], [.951, .945], [.049, .931]])
    width, height = 848, 480
    source = np.float32([[0,0], [767,0], [767,431], [0,431]])
    mapping = cv2.getPerspectiveTransform(source, quad * np.float32([width-1,height-1]))
    backdrop = rng.integers(30, 200, (height, width, 3), dtype=np.uint8)
    backdrop = cv2.GaussianBlur(backdrop, (7,7), 1.8)
    clean = cv2.resize(smooth_color_fixture(), (1920,1080)).astype(np.float32)/255
    frames = []
    for i in range(24):
        # Vary the background independently of the fixed physical tile.
        scene = np.clip(clean + (.018 * np.sin(i/5)), 0, 1).astype(np.float32)
        if marked:
            scene = apply_cinema_watermark(scene, tiles, target_psnr=39.5, tile_scale=1.)
        visible = cv2.resize(np.rint(scene*255).astype(np.uint8), (768,432), interpolation=cv2.INTER_AREA)
        camera = cv2.warpPerspective(visible, mapping, (width,height), dst=backdrop.copy(),
                                     borderMode=cv2.BORDER_TRANSPARENT)
        x, y = (0., 0.) if i == 0 else rng.uniform(-3, 3, 2)
        frames.append(cv2.warpAffine(camera, np.float32([[1,0,x],[0,1,y]]), (width,height),
                                     borderMode=cv2.BORDER_REFLECT_101))
    subprocess.run([shutil.which('ffmpeg'), '-v', 'error', '-f', 'rawvideo', '-pixel_format', 'rgb24',
                    '-video_size', '848x480', '-framerate', '24', '-i', 'pipe:0', '-c:v', 'libx264',
                    '-threads', '2', '-pix_fmt', 'yuv420p', '-b:v', '1M', '-minrate', '1M', '-maxrate', '1M',
                    '-bufsize', '1M', '-x264-params', 'nal-hrd=cbr', str(target)],
                   input=np.stack(frames).tobytes(), check=True)
    decide = scale_probe._decision
    decisions = []

    def trace(*args, **kwargs):
        if kwargs.get('decide', True):
            decisions.append(kwargs['folded'])
        return decide(*args, **kwargs)

    monkeypatch.setattr(scale_probe, '_decision', trace)
    monkeypatch.setattr(video_pipeline, '_decision', trace)
    answer = client.post('/api/decode-video', data={'quad_points': json.dumps(quad.tolist())},
                         files={'file': ('forward.mp4', target.read_bytes())}).json()
    assert answer['frames_registered'] > 15 and answer['frames_pooled'] > 15, answer['metrics']
    assert decisions == [True]
    assert answer['detected'] == marked, answer['metrics']
    if marked:
        assert {key: answer['payload'][key] for key in THEATRE} == THEATRE
    else:
        assert answer['payload'] is None


def test_close_up_rejects_interior_trapezoid():
    image = np.full((478, 848, 3), 176, np.uint8)
    outer = np.int32([[27,18], [778,26], [803,477], [17,477]])
    cv2.fillConvexPoly(image, outer, (54, 81, 107))
    cv2.polylines(image, [outer], False, (18,18,18), 5)
    subject = np.int32([[421,35], [748,35], [759,327], [258,279]])
    cv2.fillConvexPoly(image, subject, (195,205,209))
    detected = detect_screen_quad(image)
    assert detected is None or cv2.contourArea(np.float32(detected.points)) >= .64


@pytest.mark.parametrize('coverage', [.71, .83])
def test_high_coverage_laptop_screen_is_not_rejected(coverage):
    width, height = 848, 478
    rng = np.random.default_rng(103)
    room = cv2.resize(rng.integers(155, 225, (24, 42, 3), dtype=np.uint8), (width, height))
    corners = np.float32([[.112, .060], [.887, .079], [.934, .939], [.060, .958]])
    corners = np.float32([.5, .5] + (corners - .5) * np.sqrt(coverage / cv2.contourArea(corners)))
    glass = corners * np.float32([width - 1, height - 1])
    rim = glass.mean(axis=0) + (glass - glass.mean(axis=0)) * 1.025
    cv2.fillConvexPoly(room, np.rint(rim).astype(np.int32), (26, 29, 31))
    picture = np.clip(next(render_cinematic_clip(1, 752, 470)).astype(float) * .64 + 60, 0, 255).astype(np.uint8)
    source = np.float32([[0, 0], [751, 0], [751, 469], [0, 469]])
    cv2.warpPerspective(picture, cv2.getPerspectiveTransform(source, glass), (width, height), dst=room,
                        borderMode=cv2.BORDER_TRANSPARENT)
    detected = detect_screen_quad(room)
    assert detected is not None
    np.testing.assert_allclose(detected.points, corners, atol=.025)


@pytest.mark.parametrize('marked', [True, False], ids=['marked', 'unmarked'])
def test_full_frame_perimeter_pools_across_cuts_with_one_visible_side(client, marked, monkeypatch):
    width, height = 848, 478
    rng = np.random.default_rng(182)
    side = cv2.resize(rng.integers(35, 216, (46, 10, 3), dtype=np.uint8), (112, height),
                      interpolation=cv2.INTER_CUBIC)
    tile = _tile(client) if marked else None
    frames = []
    for index, picture in enumerate(_four_shots(width - side.shape[1], height)):
        if tile is not None:
            normalized = apply_cinema_watermark(picture.astype(np.float32) / 255, tile, target_psnr=36.5,
                                                tile_scale=2.)
            picture = np.rint(normalized * 255).astype(np.uint8)
        scene = np.concatenate((picture, side), axis=1)
        x, y = 8 * np.sin(index * .42), 13 * np.sin(index * .58)
        frames.append(cv2.warpAffine(scene, np.float32([[1, 0, x], [0, 1, y]]), (width, height),
                                     borderMode=cv2.BORDER_REFLECT_101))
    assert detect_screen_quad(frames[0], trim_bezel=False) is None
    data = h264_bytes(frames, width, height, 24)
    decisions = []
    decide = scale_probe._decision

    def trace(*args, **kwargs):
        if kwargs.get('decide', True):
            decisions.append(kwargs['folded'])
        return decide(*args, **kwargs)

    monkeypatch.setattr(scale_probe, '_decision', trace)
    monkeypatch.setattr(video_pipeline, '_decision', trace)
    response = client.post('/api/decode-video', files={'file': ('clipped-screen.mp4', data)})
    assert response.status_code == 200, response.text
    result = response.json()
    assert result['crop_mode'] == 'full_frame' and result['auto_quad'] is None
    assert result['frames_sampled'] == 24
    assert result['frames_registered'] >= 16 and result['frames_pooled'] >= 16, result['metrics']
    assert decisions == [True]
    _broadcast_identity(result, marked)
    print('One-sided perimeter', marked, result['frames_registered'], result['frames_pooled'], result['metrics'])


@pytest.fixture(scope='module')
def thor_frames():
    path = Path(os.environ.get('STEGALIGHT_THOR_CLIP', Path.home() / 'Downloads' / 'Thor Arrives In Wakanda.mp4'))
    if not path.is_file():
        pytest.skip('Set STEGALIGHT_THOR_CLIP to the local Thor source clip')
    capture = cv2.VideoCapture(str(path))
    try:
        assert capture.isOpened(), path
        capture.set(cv2.CAP_PROP_POS_MSEC, 1000)
        frames = []
        for index in range(72):
            assert capture.grab(), index
            if index % 3 == 0:
                ok, bgr = capture.retrieve()
                assert ok, index
                frame = cv2.resize(bgr, (1920, 1080), interpolation=cv2.INTER_AREA)
                frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        return frames
    finally:
        capture.release()


def _broadcast_camera(width, height):
    # Fixed room and frame coordinates, with a nonuniform white reflection on the glass.
    rng = np.random.default_rng(78)
    coarse = rng.integers(70, 160, (height // 12, width // 12, 3), dtype=np.uint8)
    backdrop = cv2.resize(coarse, (width, height), interpolation=cv2.INTER_CUBIC)
    quad = np.float32([[.067, .087], [.936, .062], [.924, .937], [.081, .915]])
    if height / width > .65:
        quad[:, 1] = .5 + (quad[:, 1] - .5) * .75
    corners = quad * np.float32([width - 1, height - 1])
    lid = corners.mean(0) + (corners - corners.mean(0)) * 1.035
    cv2.fillConvexPoly(backdrop, np.rint(lid).astype(np.int32), (21, 22, 24))
    y, x = np.ogrid[:height, :width]
    glare = .045 * np.exp(-((x/width - .72)**2/.045 + (y/height - .23)**2/.10))
    display = np.float32([[0, 0], [1919, 0], [1919, 1079], [0, 1079]])
    mapping = cv2.getPerspectiveTransform(display, corners)

    def photograph(frame, tile, tile_scale=2):
        if tile is not None:
            marked = apply_cinema_watermark(frame.astype(np.float32) / 255, tile, target_psnr=42.5,
                                             tile_scale=tile_scale)
            frame = np.rint(marked * 255).astype(np.uint8)
        # Prefilter before projecting, as the input display spans more pixels than the recording.
        gain = min(1., max(width / 1920, height / 1080))
        if gain < 1:
            frame = cv2.GaussianBlur(frame, (0, 0), .44 / gain)
        photo = cv2.warpPerspective(frame, mapping, (width, height), dst=backdrop.copy(),
                                    borderMode=cv2.BORDER_TRANSPARENT)
        return np.rint(photo + (255 - photo) * glare[..., None]).astype(np.uint8)

    return quad, photograph


def _broadcast_jpeg(frame):
    bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
    for quality in range(95, 24, -1):
        ok, jpeg = cv2.imencode('.jpg', bgr, [cv2.IMWRITE_JPEG_QUALITY, quality,
                                  cv2.IMWRITE_JPEG_SAMPLING_FACTOR, cv2.IMWRITE_JPEG_SAMPLING_FACTOR_420])
        assert ok
        if jpeg.size <= 192_152:
            return jpeg.tobytes(), quality
    raise AssertionError('Could not reach the forwarded JPEG size')


def _broadcast_h264(frames, target):
    ffmpeg, ffprobe = shutil.which('ffmpeg'), shutil.which('ffprobe')
    assert ffmpeg and ffprobe
    subprocess.run([ffmpeg, '-v', 'error', '-f', 'rawvideo', '-pixel_format', 'rgb24',
                    '-video_size', '848x478', '-framerate', '24', '-i', 'pipe:0', '-an', '-c:v', 'libx264',
                    '-threads', '2', '-pix_fmt', 'yuv420p', '-b:v', '1350k', '-minrate', '1350k',
                    '-maxrate', '1350k', '-bufsize', '1350k', '-x264-params', 'nal-hrd=cbr', str(target)],
                   input=np.stack(frames).tobytes(), check=True)
    probe = subprocess.run([ffprobe, '-v', 'error', '-select_streams', 'v:0', '-show_entries',
                            'stream=bit_rate,width,height,codec_name,pix_fmt', '-of', 'json', str(target)],
                           capture_output=True, check=True)
    stream = json.loads(probe.stdout)['streams'][0]
    assert (stream['width'], stream['height'], stream['codec_name'], stream['pix_fmt']) == (848, 478, 'h264', 'yuv420p')
    assert abs(int(stream['bit_rate']) / 1_350_000 - 1) < .10, stream
    return target.read_bytes(), stream


def _broadcast_video_frames(scenes, photograph, tile, tile_scale=2):
    for index, scene in enumerate(scenes):
        angle = index * .43
        dx, dy = 24 * np.sin(angle), 12 * np.sin(1.32 * angle)
        yield cv2.warpAffine(photograph(scene, tile, tile_scale), np.float32([[1, 0, dx], [0, 1, dy]]),
                             (848, 478), borderMode=cv2.BORDER_REFLECT_101)


def _broadcast_identity(answer, marked):
    assert answer['detected'] == marked, answer['metrics']
    if marked:
        assert {key: answer['payload'][key] for key in THEATRE} == THEATRE
        assert answer['metrics']['hamming_distance'] <= 6, answer['metrics']
    else:
        assert answer['payload'] is None


@pytest.mark.parametrize('marked', [True, False], ids=['marked', 'unmarked'])
def test_broadcast_2x_survives_whatsapp_192kb_jpeg(client, thor_frames, marked):
    quad, photograph = _broadcast_camera(1600, 1200)
    # The still comes from the fixed three-second position in the source clip.
    jpeg, quality = _broadcast_jpeg(photograph(thor_frames[16], _tile(client) if marked else None))
    response = client.post('/api/decode', data={'quad_points': json.dumps(quad.tolist())},
                           files={'file': ('broadcast.jpg', jpeg)})
    assert response.status_code == 200, response.text
    answer = response.json()
    print('Broadcast JPEG', marked, len(jpeg), quality, answer['metrics'])
    _broadcast_identity(answer, marked)


@pytest.mark.parametrize('marked', [True, False], ids=['marked', 'unmarked'])
def test_broadcast_2x_survives_whatsapp_480p_1350kbps_video(client, tmp_path, thor_frames, marked):
    quad, photograph = _broadcast_camera(848, 478)
    tile = _tile(client) if marked else None
    frames = list(_broadcast_video_frames(thor_frames, photograph, tile))
    clip, stream = _broadcast_h264(frames, tmp_path / 'broadcast.mp4')
    response = client.post('/api/decode-video', data={'quad_points': json.dumps(quad.tolist())},
                           files={'file': ('broadcast.mp4', clip)})
    assert response.status_code == 200, response.text
    answer = response.json()
    print('Broadcast H264', marked, stream, answer['metrics'],
          {key: answer[key] for key in ('frames_sampled', 'frames_registered', 'frames_pooled')})
    _broadcast_identity(answer, marked)
    if marked:
        assert answer['frames_registered'] > 15 and answer['frames_pooled'] > 15
