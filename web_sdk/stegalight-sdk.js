/* StegaLight signed overlay, with no dependencies or build step. */
(() => {
  'use strict';

  const PERIOD = 256;
  const CHANNELS = PERIOD * PERIOD * 3;
  const FRAME_MS = 1000 / 60;
  const PROFILES = {
    calibrated: {light: [1.80, 1.80, 1.80], dark: [1.10, 1.00, 2.15]},
    phase5: {light: [1.15, 1.15, 1.15], dark: [.55, .50, 1.15]},
  };
  let active = null;

  function canvas(width, height) {
    const element = document.createElement('canvas');
    element.width = width;
    element.height = height;
    return element;
  }

  function strengthValue(value) {
    if (!Number.isFinite(value) || value < 0 || value > 4) {
      throw new RangeError('Strength must be between 0 and 4');
    }
    return value;
  }

  function clamp(value) {
    return Math.min(1, Math.max(0, value));
  }

  function tileScaleValue(scale) {
    if (scale !== 1 && scale !== 2) throw new RangeError('Tile scale must be 1 or 2');
    return scale;
  }

  function displayTile(tile, scale) {
    if (scale === 1) return tile;
    const side = PERIOD * scale;
    const values = new Float32Array(side * side * 3);
    const coordinates = Array.from({length: side}, (_, i) => {
      const x = (i + .5) / scale - .5;
      const left = Math.floor(x);
      return [(left + PERIOD) % PERIOD, (left + 1) % PERIOD, x - left];
    });
    for (let y = 0, out = 0; y < side; y++) {
      const [top, bottom, fy] = coordinates[y];
      for (let x = 0; x < side; x++) {
        const [left, right, fx] = coordinates[x];
        for (let c = 0; c < 3; c++, out++) {
          const a = tile[(top * PERIOD + left) * 3 + c] * (1 - fx) + tile[(top * PERIOD + right) * 3 + c] * fx;
          const b = tile[(bottom * PERIOD + left) * 3 + c] * (1 - fx) + tile[(bottom * PERIOD + right) * 3 + c] * fx;
          values[out] = a * (1 - fy) + b * fy;
        }
      }
    }
    return values;
  }

  function themeValue(theme) {
    if (!['auto', 'light', 'dark'].includes(theme)) throw new RangeError('Invalid overlay theme');
    return theme;
  }

  function themeGains(theme, stealthDark, profile) {
    const dark = theme === 'dark' || (theme === 'auto' && window.matchMedia('(prefers-color-scheme: dark)').matches);
    if (!Object.hasOwn(PROFILES, profile)) throw new RangeError('Invalid overlay profile');
    return PROFILES[profile][dark && stealthDark ? 'dark' : 'light'];
  }

  function layerPixels(tile, strength, polarity, channels) {
    const pos = new Uint8ClampedArray(tile.length / 3 * 4);
    const neg = new Uint8ClampedArray(pos.length);
    const gain = channels.map(channel => channel * strength * polarity);
    for (let i = 0, j = 0; i < tile.length; i += 3, j += 4) {
      for (let c = 0; c < 3; c++) {
        const delta = gain[c] * tile[i + c];
        pos[j + c] = Math.round(255 * clamp(delta));
        neg[j + c] = Math.round(255 * (1 - clamp(-delta)));
      }
      pos[j + 3] = neg[j + 3] = 255;
    }
    return [pos, neg];
  }

  function overlayLayer(mode) {
    const element = canvas(1, 1);
    element.setAttribute('aria-hidden', 'true');
    Object.assign(element.style, {
      position: 'fixed', inset: '0', width: '100vw', height: '100vh',
      pointerEvents: 'none', zIndex: '2147483647', mixBlendMode: mode,
      margin: '0', padding: '0', border: '0', maxWidth: 'none', maxHeight: 'none',
      visibility: 'hidden', display: 'block',
    });
    document.documentElement.appendChild(element);
    return element;
  }

  function paint(state, polarity) {
    if (!state.patterns || polarity === state.polarity) return;
    state.layers.forEach((layer, index) => {
      const ctx = layer.getContext('2d');
      ctx.fillStyle = state.patterns[polarity][index];
      ctx.fillRect(0, 0, layer.width, layer.height);
    });
    state.polarity = polarity;
  }

  function syncPixels(state) {
    const dpr = window.devicePixelRatio || 1;
    const width = Math.max(1, Math.round(window.innerWidth * dpr));
    const height = Math.max(1, Math.round(window.innerHeight * dpr));
    state.layers.forEach(layer => {
      if (layer.width !== width) layer.width = width;
      if (layer.height !== height) layer.height = height;
    });
    const polarity = state.polarity || 1;
    state.polarity = 0;
    paint(state, polarity);
  }

  function resetAnimation(state) {
    window.cancelAnimationFrame(state.frame);
    state.layers.forEach(layer => {
      layer.style.visibility = state.visible && state.tile ? 'visible' : 'hidden';
    });
    paint(state, 1);
    if (!state.visible || !state.temporalMode || !state.tile) return;

    function tick(now) {
      paint(state, Math.floor(now / FRAME_MS) % 2 ? -1 : 1);
      state.frame = window.requestAnimationFrame(tick);
    }
    state.frame = window.requestAnimationFrame(tick);
  }

  function updatePatterns(state) {
    if (!state.tile) return;
    const side = PERIOD * state.tileScale;
    state.patterns = {};
    const gains = themeGains(state.theme, state.stealthDark, state.profile);
    for (const sign of [1, -1]) {
      state.patterns[sign] = layerPixels(state.displayTile, state.strength, sign, gains).map((pixels, i) => {
        const pattern = canvas(side, side);
        pattern.getContext('2d').putImageData(new ImageData(pixels, side, side), 0, 0);
        return state.layers[i].getContext('2d').createPattern(pattern, 'repeat');
      });
    }
    state.polarity = 0;
    resetAnimation(state);
  }

  function payloadValue({userId, machineName, timestampMin = null}) {
    if (!Number.isInteger(userId) || userId < 0 || userId > 0xffffff) throw new RangeError('Invalid user ID');
    if (typeof machineName !== 'string' || !machineName.trim() || machineName.length > 128) {
      throw new RangeError('Invalid machine name');
    }
    if (timestampMin !== null && (!Number.isInteger(timestampMin) || timestampMin < 0 || timestampMin > 65535)) {
      throw new RangeError('Invalid wrapped timestamp minute');
    }
    return {userId, machineName, timestampMin};
  }

  async function fetchTile(state) {
    state.request?.abort();
    const request = new AbortController();
    state.request = request;
    const {userId, machineName, timestampMin} = state.payload;
    const query = new URLSearchParams({user_id: userId, machine_name: machineName, format: 'f32'});
    if (timestampMin !== null) query.set('timestamp_min', timestampMin);
    try {
      const response = await fetch(`${state.apiBase}/api/tile?${query}`, {signal: request.signal, cache: 'no-store'});
      if (!response.ok) throw new Error(`Tile request failed (${response.status})`);
      const bytes = await response.arrayBuffer();
      if (bytes.byteLength !== CHANNELS * 4) throw new Error('Tile response has an unexpected size');
      if (active !== state || request.signal.aborted) return;
      const view = new DataView(bytes);
      const tile = new Float32Array(CHANNELS);
      for (let i = 0; i < tile.length; i++) tile[i] = view.getFloat32(i * 4, true);
      if (!tile.every(Number.isFinite)) throw new Error('Tile response contains invalid residuals');
      state.tile = tile;
      state.displayTile = displayTile(tile, state.tileScale);
      updatePatterns(state);
    } catch (error) {
      if (!request.signal.aborted) throw error;
    } finally {
      if (state.request === request) state.request = null;
    }
  }

  function requireActive() {
    if (!active) throw new Error('Call StegaLight.init() first');
    return active;
  }

  function destroy() {
    if (!active) return;
    const state = active;
    active = null;
    state.request?.abort();
    window.clearInterval(state.timer);
    window.cancelAnimationFrame(state.frame);
    window.removeEventListener('resize', state.resize);
    state.dprQuery?.removeEventListener('change', state.watchDpr);
    state.themeQuery.removeEventListener('change', state.watchTheme);
    state.layers.forEach(layer => layer.remove());
  }

  window.StegaLight = {
    async init(options = {}) {
      const {apiBase = '', strength = 1, temporalMode = false, refreshSeconds = 60,
        theme = 'auto', stealthDark = true, profile = 'calibrated', tileScale = 1} = options;
      const payload = payloadValue(options);
      strengthValue(strength);
      tileScaleValue(tileScale);
      themeGains(themeValue(theme), stealthDark, profile);
      if (!Number.isFinite(refreshSeconds) || refreshSeconds < 0 || refreshSeconds > 86400) {
        throw new RangeError('Invalid tile refresh interval');
      }
      destroy();
      const state = {
        apiBase: String(apiBase).replace(/\/+$/, ''), strength, temporalMode: Boolean(temporalMode),
        payload, theme, stealthDark, profile, tileScale, visible: true, layers: [overlayLayer('screen'), overlayLayer('multiply')],
      };
      active = state;
      state.resize = () => syncPixels(state);
      state.watchDpr = () => {
        state.dprQuery?.removeEventListener('change', state.watchDpr);
        state.dprQuery = window.matchMedia(`(resolution: ${window.devicePixelRatio || 1}dppx)`);
        state.dprQuery.addEventListener('change', state.watchDpr);
        state.resize();
      };
      window.addEventListener('resize', state.resize);
      state.themeQuery = window.matchMedia('(prefers-color-scheme: dark)');
      state.watchTheme = () => { if (state.theme === 'auto') updatePatterns(state); };
      state.themeQuery.addEventListener('change', state.watchTheme);
      state.watchDpr();
      // Automatic timestamps advance with UTC minutes; explicit timestamps stay pinned.
      if (refreshSeconds > 0) {
        state.timer = window.setInterval(() => {
          if (state.payload.timestampMin === null && !state.request) {
            fetchTile(state).catch(error => console.warn('StegaLight', error));
          }
        }, refreshSeconds * 1000);
      }
      await fetchTile(state);
    },

    setStrength(mult) {
      const state = requireActive();
      state.strength = strengthValue(mult);
      updatePatterns(state);
    },

    setTileScale(scale) {
      const state = requireActive();
      state.tileScale = tileScaleValue(scale);
      if (state.tile) state.displayTile = displayTile(state.tile, scale);
      updatePatterns(state);
    },

    getChannelGains() {
      const state = requireActive();
      return themeGains(state.theme, state.stealthDark, state.profile).map(gain => gain * state.strength);
    },

    setTheme(theme, {stealthDark} = {}) {
      const state = requireActive();
      state.theme = themeValue(theme);
      if (stealthDark !== undefined) state.stealthDark = Boolean(stealthDark);
      updatePatterns(state);
    },

    setPayload(payload) {
      const state = requireActive();
      state.payload = payloadValue(payload);
      state.tile = state.displayTile = state.patterns = null;
      resetAnimation(state);
      return fetchTile(state);
    },

    setTemporalMode(enabled) {
      const state = requireActive();
      state.temporalMode = Boolean(enabled);
      resetAnimation(state);
    },

    setVisible(visible) {
      const state = requireActive();
      state.visible = Boolean(visible);
      resetAnimation(state);
    },

    destroy,

    getTilePreviewDataUrl() {
      const tile = requireActive().tile;
      if (!tile) return null;
      const preview = canvas(PERIOD, PERIOD);
      const ctx = preview.getContext('2d');
      const data = ctx.createImageData(PERIOD, PERIOD);
      for (let i = 0, j = 0; i < tile.length; i += 3, j += 4) {
        for (let c = 0; c < 3; c++) data.data[j + c] = Math.round(255 * clamp(.5 + 18 * tile[i + c]));
        data.data[j + 3] = 255;
      }
      ctx.putImageData(data, 0, 0);
      return preview.toDataURL('image/png');
    },

    // Snapshot the current tile so export and live painting share the same payload.
    getTileSnapshot() {
      return requireActive().tile?.slice() ?? null;
    },

    compositeCanvas(sourceCanvas, signedTileFloat32, strength = 1,
      {theme = active?.theme ?? 'auto', stealthDark = active?.stealthDark ?? true,
        profile = active?.profile ?? 'calibrated', tileScale = active?.tileScale ?? 1} = {}) {
      strengthValue(strength);
      if (!(signedTileFloat32 instanceof Float32Array) || signedTileFloat32.length !== CHANNELS) {
        throw new TypeError('Expected a Float32Array containing 256×256 interleaved RGB pixels');
      }
      const output = canvas(sourceCanvas.width, sourceCanvas.height);
      const ctx = output.getContext('2d', {willReadFrequently: true});
      ctx.drawImage(sourceCanvas, 0, 0);
      const image = ctx.getImageData(0, 0, output.width, output.height);
      const gains = themeGains(themeValue(theme), stealthDark, profile);
      const side = PERIOD * tileScaleValue(tileScale);
      const [pos, neg] = layerPixels(displayTile(signedTileFloat32, tileScale), strength, 1, gains);
      for (let y = 0; y < output.height; y++) {
        for (let x = 0; x < output.width; x++) {
          const out = (y * output.width + x) * 4;
          const tile = ((y % side) * side + x % side) * 4;
          for (let c = 0; c < 3; c++) {
            const b = image.data[out + c] / 255;
            const p = pos[tile + c] / 255;
            const n = neg[tile + c] / 255;
            image.data[out + c] = Math.round(255 * (b + (1 - b) * p) * n);
          }
        }
      }
      ctx.putImageData(image, 0, 0);
      return output;
    },
  };
})();
