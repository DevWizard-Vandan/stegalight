"""Calibrated camera capture, laptop glass detection, and visible transfer."""

import base64
import hashlib
import io

import cv2
import numpy as np
import pytest
from PIL import Image

from decoder_api.screen_detector import detect_screen_quad
from tests import test_phase4 as phase4
from tests.test_phase4 import client, residual
from tests.test_phase5 import _sdk_composite


@pytest.mark.parametrize('theme', ['light', 'dark'])
def test_calibrated_overlay_recovers_scaled_jpeg(client, residual, theme):
    screen = phase4._dashboard(theme == 'dark', side=1024)
    if theme == 'dark':
        screen = np.maximum(screen, [23, 32, 43]).astype(np.uint8)
    marked = _sdk_composite(screen, residual, theme, profile='calibrated')
    capture = cv2.resize(marked, None, fx=.74, fy=.74, interpolation=cv2.INTER_AREA)
    result = phase4._decode(client, capture, quality=60)
    phase4._assert_payload(result)
    assert result['metrics']['hamming_distance'] <= 4, result['metrics']


def _thick_chin_room(display):
    h, w = 1060, 1460
    image = np.full((h, w, 3), (156, 139, 120), np.uint8)
    image[805:] = (122, 93, 74)
    lid = np.full((756, 1060, 3), (17, 17, 20), np.uint8)
    lid[10:650, 18:1042] = display  # 106 px below the glass, or 14% of the lid height.
    cv2.putText(lid, 'DISPLAY', (480, 711), cv2.FONT_HERSHEY_SIMPLEX, .6, (38, 38, 39), 1)
    corners = np.float32([[145, 132], [1180, 159], [1215, 863], [106, 880]])
    transform = cv2.getPerspectiveTransform(np.float32([[0, 0], [1059, 0], [1059, 755], [0, 755]]), corners)
    cv2.warpPerspective(lid, transform, (w, h), dst=image, borderMode=cv2.BORDER_TRANSPARENT)
    glass = np.float32([[[18, 10], [1041, 10], [1041, 649], [18, 649]]])
    expected = cv2.perspectiveTransform(glass, transform)[0] / [w - 1, h - 1]
    return image, expected


@pytest.mark.parametrize('dark', [True, False], ids=['dark', 'light'])
def test_thick_chin_does_not_extend_auto_crop(client, residual, dark):
    display = phase4._dashboard(dark)[:640]
    display = _sdk_composite(display, residual, 'dark' if dark else 'light', profile='calibrated')
    image, expected = _thick_chin_room(display)
    quad = detect_screen_quad(image)
    assert quad is not None
    np.testing.assert_allclose(quad.points, expected, atol=.018)
    assert quad.target_size == (1024, 640)
    result = phase4._decode(client, image, quality=60)
    phase4._assert_payload(result)
    assert result['crop_mode'] == 'auto_screen'
    np.testing.assert_allclose(result['auto_quad'], expected, atol=.018)


def _pro_encode(client, payload, filename):
    response = client.post('/api/optibridge/encode', json={
        'mode': 'pro', 'filename': filename, 'file_b64': base64.b64encode(payload).decode('ascii'),
    })
    assert response.status_code == 200, response.text
    return response.json()


def _pro_upload(frames, *, quality=None):
    files = []
    for index, frame in enumerate(frames):
        data = base64.b64decode(frame['png_b64'])
        if quality is not None:
            image = Image.open(io.BytesIO(data)).convert('RGB')
            canvas = Image.new('RGB', (760, 680), '#18202b')
            canvas.paste(image, (95, 64))
            data = phase4._encoded(np.asarray(canvas), quality)
        files.append(('files', (f'frame-{index}.png', data)))
    return files


def test_pro_recovers_512_bytes_after_dropped_systematic_frame(client):
    prefix, suffix = b'{"dataset":"', b'"}'
    payload = prefix + b'x' * (512 - len(prefix) - len(suffix)) + suffix
    package = _pro_encode(client, payload, 'sample.json')
    data_count = package['data_shards']
    assert package['repair_shards'] == (2 * data_count + 4) // 5
    frames = package['frames']
    # Lose a complete systematic frame without removing its repairs.
    dropped = min((frame for frame in frames if frame['shard_indices'][0] < data_count),
                  key=lambda frame: len(frame['shard_indices']))
    remaining = [frame for frame in frames if frame is not dropped]
    assert len(dropped['shard_indices']) >= .25 * data_count
    response = client.post('/api/optibridge/decode', data={'mode': 'pro'}, files=_pro_upload(remaining, quality=70))
    assert response.status_code == 200, response.text
    result = response.json()
    assert result['integrity_verified'], result
    assert result['repaired_shards'] == len(dropped['shard_indices'])
    assert result['filename'] == 'sample.json' and result['session_id'] == package['session_id']
    assert base64.b64decode(result['file_b64']) == payload
    assert result['sha256'] == hashlib.sha256(payload).hexdigest()
    assert result['kbps'] > 0 and result['bytes_per_second'] > 0


def test_pro_maximum_binary_file_and_incomplete_session(client):
    payload = np.random.default_rng(554).bytes(4096)
    package = _pro_encode(client, payload, 'sample.bin')
    frames = package['frames']
    incomplete = client.post('/api/optibridge/decode', data={'mode': 'pro'}, files=_pro_upload(frames[:1])).json()
    assert incomplete['integrity_verified'] is False and 'file_b64' not in incomplete
    response = client.post('/api/optibridge/decode', data={'mode': 'pro'}, files=_pro_upload(frames[4:]))
    assert response.status_code == 200, response.text
    result = response.json()
    assert result['integrity_verified'] and 12 <= result['repaired_shards'] <= package['repair_shards']
    assert base64.b64decode(result['file_b64']) == payload
    assert result['sha256'] == hashlib.sha256(payload).hexdigest()


def test_pro_video_upload_reports_recording_rate(client, tmp_path):
    payload = np.random.default_rng(38).bytes(1536)
    package = _pro_encode(client, payload, 'recording.bin')
    recording = tmp_path / 'capture.mp4'
    width, height = 960, 720
    writer = cv2.VideoWriter(str(recording), cv2.VideoWriter_fourcc(*'mp4v'), 30, (width, height))
    assert writer.isOpened()
    try:
        for frame in package['frames'][1:]:
            png = np.frombuffer(base64.b64decode(frame['png_b64']), np.uint8)
            picture = cv2.imdecode(png, cv2.IMREAD_COLOR)
            h, w = picture.shape[:2]
            scene = np.full((height, width, 3), 38, dtype=np.uint8)
            scene[78:78 + h, 120:120 + w] = picture
            for _ in range(5):
                writer.write(scene)
    finally:
        writer.release()
    response = client.post('/api/optibridge/decode', data={'mode': 'pro'},
                           files={'video': ('capture.mp4', recording.read_bytes(), 'video/mp4')})
    assert response.status_code == 200, response.text
    result = response.json()
    assert result['integrity_verified'], result
    assert base64.b64decode(result['file_b64']) == payload
    assert result['repaired_shards'] >= 3 and result['rate_basis'] == 'recording'
    assert result['kbps'] > 0 and result['bytes_per_second'] > 0


def test_pro_live_receiver_reports_progress_then_verified_file(client):
    payload = b'approved test file\n' * 19
    package = _pro_encode(client, payload, 'camera.txt')
    with client.websocket_connect('/api/optibridge/live', headers={'origin': 'http://testserver'}) as socket:
        socket.send_bytes(base64.b64decode(package['frames'][-1]['png_b64']))
        progress = socket.receive_json()
        assert not progress['integrity_verified'] and progress['shards_received'] > 0
        for frame in package['frames'][:-1]:
            socket.send_bytes(base64.b64decode(frame['png_b64']))
            verified = socket.receive_json()
            if verified['integrity_verified']:
                break
        assert verified['rate_basis'] == 'live_camera'
        assert verified['sha256'] == hashlib.sha256(payload).hexdigest()
        assert base64.b64decode(verified['file_b64']) == payload
