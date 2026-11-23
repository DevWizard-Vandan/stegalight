"""Exercise the real cinema scripts and API tile in Chromium."""

import base64
import json
import os
from pathlib import Path
import re
import shutil
import subprocess

import numpy as np

from decoder_api.service import png_bytes, read_rgb_image
from cinema_engine.jnd_mask import periodic_tile


def smooth_color_fixture():
    """An asymmetric, low-frequency scene for testing the carrier without host interference."""
    y, x = np.mgrid[:540, :960] / np.array([540, 960])[:, None, None]
    return np.rint(np.stack((98+35*x+10*y, 112+25*y-9*x, 130+25*x-16*y), axis=-1)).astype(np.uint8)


FIXTURE = """
<script>
const fixture = new Image();
fixture.src = 'FIXTURE_IMAGE';
const video = document.querySelector('video');
for (const [key, getter] of Object.entries({
  readyState: () => fixture.complete && fixture.naturalWidth ? 4 : 0,
  videoWidth: () => fixture.naturalWidth,
  videoHeight: () => fixture.naturalHeight,
})) Object.defineProperty(video, key, {get: getter});
const drawImage = CanvasRenderingContext2D.prototype.drawImage;
CanvasRenderingContext2D.prototype.drawImage = function (source, ...args) {
  return drawImage.call(this, source === video ? fixture : source, ...args);
};
window.requestAnimationFrame = callback => setTimeout(() => callback(performance.now()), 100);
const gl = document.querySelector('#cinema-output').getContext('webgl2', {alpha: false, antialias: false});
const draw = gl.drawArrays.bind(gl);
const framebuffer = gl.bindFramebuffer.bind(gl);
let probe = null, emitted = false;
gl.bindFramebuffer = (target, value) => { framebuffer(target, value); probe = value; };
gl.drawArrays = (...args) => {
  draw(...args);
  if (probe || emitted || document.querySelector('#cinema-fullscreen').disabled || !fixture.naturalWidth) return;
  const program = gl.getParameter(gl.CURRENT_PROGRAM);
  const strength = gl.getUniformLocation(program, 'strength');
  const gain = gl.getUniform(program, strength);
  if (gain <= 0) return;
  emitted = true;
  const marked = gl.canvas.toDataURL('image/png');
  gl.uniform1f(strength, 0);
  draw(...args);
  const unmarked = gl.canvas.toDataURL('image/png');
  gl.uniform1f(strength, gain);
  draw(...args);
  document.querySelector('#frame-result').textContent = JSON.stringify({marked, unmarked});
};
const params = new URLSearchParams('FIXTURE_PARAMS');
document.querySelector('#cinema-strength').value = params.get('profile');
// Exercise the actual page default in the broadcast cases.
if (params.get('scale') === '1') document.querySelector('#cinema-tile-scale').value = '1';
if (params.get('full') === '1') {
  const stage = document.querySelector('#cinema-drop');
  stage.style.width = params.get('scale') === '2' ? '960px' : '500px';
  stage.style.height = params.get('scale') === '2' ? '540px' : '281px';
  Object.defineProperty(window, 'devicePixelRatio', {value: 2});
  Object.defineProperty(document, 'fullscreenElement', {value: stage});
}
window.fetch = async url => {
  if (url === '/api/cinema/presets') return new Response('FIXTURE_PRESETS');
  const params = new URLSearchParams(url.split('?')[1]);
  if (!url.startsWith('/api/tile?') || params.get('user_id') !== '1024' ||
      params.get('machine_name') !== 'PVR-MUM-IMAX4' || params.get('format') !== 'f32') throw Error(url);
  const bytes = Uint8Array.from(atob('FIXTURE_TILE'), char => char.charCodeAt(0));
  return new Response(bytes, {headers: {'X-Timestamp-Min': '23014'}});
};
</script>
<pre id="frame-result"></pre>
"""


def browser_frame(client, pixels, profile, fullscreen, profile_path, *, tile_scale=1):
    browser = os.environ.get('STEGALIGHT_CHROMIUM') or next(
        (str(path) for path in (
            Path(os.environ.get('PROGRAMFILES', '/opt')) / 'Google/Chrome/Application/chrome.exe',
            Path(os.environ.get('PROGRAMFILES(X86)', '/opt')) / 'Microsoft/Edge/Application/msedge.exe',
        ) if path.is_file()), None) or shutil.which('chromium') or shutil.which('google-chrome')
    if browser is None:
        raise RuntimeError('Set STEGALIGHT_CHROMIUM to a Chromium executable')
    flags = [
        '--headless', '--no-sandbox', '--disable-crash-reporter', '--disable-breakpad',
        '--disable-extensions', '--disable-background-networking', '--no-proxy-server',
        '--disable-features=HttpsUpgrades', '--no-first-run', '--enable-unsafe-swiftshader',
        '--use-angle=swiftshader', '--dump-dom', '--virtual-time-budget=5500',
        f'--user-data-dir={profile_path}',
    ]
    # Mirror real ASGI responses into a local document so the test also runs
    # in Chromium sandboxes that prohibit loopback network requests.
    tile = client.get('/api/tile', params=dict(user_id=1024, machine_name='PVR-MUM-IMAX4', timestamp_min=23014, format='f32'))
    assert tile.status_code == 200
    presets = client.get('/api/cinema/presets').text
    page = client.get('/cinema-demo').text
    setup = (FIXTURE.replace('FIXTURE_IMAGE', 'data:image/png;base64,'+base64.b64encode(png_bytes(pixels)).decode())
             .replace('FIXTURE_PARAMS', f'profile={profile}&full={int(fullscreen)}&scale={tile_scale}')
             .replace("'FIXTURE_PRESETS'", json.dumps(presets))
             .replace('FIXTURE_TILE', base64.b64encode(tile.content).decode()))
    scripts = []
    for name in ('common.js', 'cinema.js'):
        page = page.replace(f'<script src="/static/{name}" defer></script>', '')
        scripts.append('<script>'+client.get('/static/'+name).text+'</script>')
    for name in ('styles.css', 'cinema.css'):
        page = page.replace(f'<link rel="stylesheet" href="/static/{name}">',
                            '<style>'+client.get('/static/'+name).text+'</style>')
    document = profile_path.with_suffix('.html')
    document.write_text(page.replace('</body>', setup+''.join(scripts)+'</body>'), encoding='utf8')
    completed = subprocess.run([browser, *flags, document.resolve().as_uri()], capture_output=True,
                               text=True, encoding='utf8', errors='replace', timeout=40)
    match = re.search(r'<pre id="frame-result">(\{[^<]+\})</pre>', completed.stdout)
    assert completed.returncode == 0 and match, (completed.stderr[-1200:], completed.stdout[-350:])
    frames = json.loads(match[1])
    return tuple(base64.b64decode(frames[key].split(',', 1)[1]) for key in ('marked', 'unmarked'))


def emission_metrics(marked, unmarked, tile, *, tile_scale=1):
    residual = (read_rgb_image(marked).astype(np.float32) - read_rgb_image(unmarked)) / 255
    height, width = residual.shape[:2]
    tile = periodic_tile(tile, tile_scale)
    period = tile.shape[0]

    def correlation(a, b):
        return float(np.sum(a*b) / np.sqrt(np.sum(a*a) * np.sum(b*b)))

    def repeated(pattern):
        return pattern[np.arange(height)[:, None] % period, np.arange(width) % period]

    orientations = dict(normal=tile, y_flip=tile[::-1], x_flip=tile[:, ::-1], rot180=tile[::-1, ::-1])
    corr = {name: correlation(residual, repeated(pattern)) for name, pattern in orientations.items()}
    periods = []
    for field in (residual, residual.transpose(1, 0, 2)):
        periods.append(max(range(period - 56, min(period + 45, len(field))),
                           key=lambda lag: correlation(field[lag:], field[:-lag])))
    return dict(correlation=corr, periods=periods, psnr=float(-10*np.log10(np.mean(residual**2))),
                size=[width, height])

