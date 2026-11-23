"""Coverage for the Phase 5 forensic API and browser compositor."""

import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pytest

from decoder_api.screen_detector import detect_screen_quad
from tests import test_phase4 as phase4
from tests.test_phase4 import client, residual


def test_fast_multiscale_decode_latency_and_accuracy(client, residual):
    marked = phase4._composite(phase4._dashboard(True), residual, strength=3)
    capture = phase4._camera_capture(marked)
    scaled = cv2.resize(capture, None, fx=.74, fy=.74, interpolation=cv2.INTER_AREA)
    result = phase4._decode(client, scaled, quality=60)
    phase4._assert_payload(result)
    health = client.get('/api/health').json()
    if health['device'] == 'cuda':
        assert result['metrics']['processing_ms'] < 3500, result['metrics']


_COMPOSITOR = r"""
const fs = require('node:fs');
const vm = require('node:vm');
const [script, widthArg, heightArg, theme, profile] = process.argv.slice(1);
const width = Number(widthArg), height = Number(heightArg);
const input = fs.readFileSync(0);
const pixelBytes = width * height * 3;
const tile = new Float32Array(input.buffer, input.byteOffset + pixelBytes, 256 * 256 * 3);
const data = new Uint8ClampedArray(width * height * 4);
for (let i = 0, j = 0; i < pixelBytes; i += 3, j += 4) {
  data.set([...input.subarray(i, i + 3), 255], j);
}
global.window = {};
global.document = {createElement: () => ({getContext: () => ({
  drawImage() {}, getImageData: () => ({data}), putImageData() {},
})})};
vm.runInThisContext(fs.readFileSync(script, 'utf8'));
window.StegaLight.compositeCanvas({width, height}, tile, 1, {theme, profile});
const out = Buffer.alloc(pixelBytes);
for (let i = 0, j = 0; i < pixelBytes; i += 3, j += 4) out.set(data.subarray(j, j + 3), i);
process.stdout.write(out);
"""


def _sdk_composite(screen, tile, theme, profile='phase5'):
    node = shutil.which('node')
    if node is None:
        pytest.skip('Node.js is needed to exercise the SDK compositor')
    script = Path(__file__).resolve().parents[1] / 'web_sdk' / 'stegalight-sdk.js'
    height, width = screen.shape[:2]
    result = subprocess.run([node, '-e', _COMPOSITOR, str(script), str(width), str(height), theme, profile],
                            input=screen.tobytes() + tile.tobytes(), capture_output=True, check=True)
    return np.frombuffer(result.stdout, np.uint8).reshape(screen.shape)


def test_weber_law_dark_and_light_sdk_invisibility_and_recovery(client, residual):
    dark = phase4._dashboard(True)
    dark_marked = _sdk_composite(dark, residual, 'dark')
    balanced = _sdk_composite(dark, residual, 'light')
    dark_delta = dark_marked.astype(np.float32) - dark
    balanced_delta = balanced.astype(np.float32) - dark
    assert np.all(np.abs(dark_delta[..., :2]).mean((0, 1)) < np.abs(balanced_delta[..., :2]).mean((0, 1)))
    assert -10 * np.log10(np.mean((dark_delta / 255) ** 2)) >= 41.5
    light = phase4._dashboard(False)
    light_marked = _sdk_composite(light, residual, 'light')
    for marked, max_jpeg_repairs in ((dark_marked, 4), (light_marked, 0)):
        crop = marked[110:878, 103:871]
        clean = phase4._decode(client, crop)
        phase4._assert_payload(clean)
        assert clean['metrics']['hamming_distance'] == 0, clean['metrics']
        compressed = phase4._decode(client, crop, quality=60)
        phase4._assert_payload(compressed)
        assert compressed['metrics']['hamming_distance'] <= max_jpeg_repairs, compressed['metrics']


def _room(screen):
    h, w = 1250, 1640
    room = np.full((h, w, 3), (154, 140, 126), np.uint8)
    cv2.rectangle(room, (0, 870), (w, h), (108, 84, 64), -1)
    cv2.circle(room, (1450, 320), 142, (194, 174, 145), -1)
    cv2.ellipse(room, (1150, 995), (120, 47), 7, 0, 360, (64, 52, 49), -1)
    quad = np.float32([[105, 153], [989, 185], [1040, 755], [68, 796]])
    bezel = np.rint((quad - quad.mean(0)) * 1.043 + quad.mean(0)).astype(np.int32)
    cv2.fillConvexPoly(room, bezel, (15, 16, 19))
    sh, sw = screen.shape[:2]
    source = np.float32([[0, 0], [sw - 1, 0], [sw - 1, sh - 1], [0, sh - 1]])
    matrix = cv2.getPerspectiveTransform(source, quad)
    return cv2.warpPerspective(screen, matrix, (w, h), dst=room, borderMode=cv2.BORDER_TRANSPARENT), quad


@pytest.mark.parametrize('dark', [True, False], ids=['dark', 'light'])
def test_auto_monitor_detection_dark_and_light_room_photo(client, residual, dark):
    screen = phase4._composite(phase4._dashboard(dark)[:640, :1024], residual, strength=3.5)
    room, quad = _room(screen)
    detected = detect_screen_quad(room)
    assert detected is not None
    expected = quad / [room.shape[1] - 1, room.shape[0] - 1]
    np.testing.assert_allclose(detected.points, expected, atol=.028)
    result = phase4._decode(client, room, quality=60)
    phase4._assert_payload(result)
    assert result['crop_mode'] == 'auto_screen'
    np.testing.assert_allclose(result['auto_quad'], expected, atol=.028)
    manual = phase4._decode(client, room, quality=60, corners=expected.tolist(), target=[1024, 640])
    phase4._assert_payload(manual)
    assert manual['crop_mode'] == 'manual' and manual['auto_quad'] is None


def test_phase5_unmarked_zero_false_positives(client):
    for i in range(20):
        screen = phase4._dashboard(i % 2 == 0, seed=300 + i, side=544)
        if i % 4 == 0:
            screen, _ = _room(screen[:340, :])
        result = phase4._decode(client, screen, quality=60 + 10 * (i % 3))
        assert not result['detected'] and result['payload'] is None, (i, result['metrics'])
