'use strict';

(() => {
  const video = $('cinema-source');
  const output = $('cinema-output');
  const stage = $('cinema-drop');
  const fullscreen = $('cinema-fullscreen');
  const targets = {studio: 46, hybrid: 42.5, calibration: 39.5};
  const raw = node('canvas');
  const painter = raw.getContext('2d', {willReadFrequently: true});
  const gl = output.getContext('webgl2', {alpha: false, antialias: false});
  let renderer, presets, tileRequest, minute, picked, sourceUrl, exportUrl;
  let lastTime = -1, lastMetrics = 0, dirty = true;
  const status = $('cinema-status');

  function createRenderer() {
    const vertex = `#version 300 es
      void main(){gl_Position=vec4(gl_VertexID==1?3.:-1.,gl_VertexID==2?3.:-1.,0.,1.);}`;
    const fragment = `#version 300 es
      precision highp float;
      uniform sampler2D source;
      uniform highp sampler2D residual;
      uniform ivec2 dims;
      uniform float strength;
      uniform float tileScale;
      uniform bool floatLinear;
      uniform bool inspect;
      uniform int pass;
      out vec4 result;
      const vec3 luma=vec3(.2126,.7152,.0722);
      const int bayer[16]=int[16](0,8,2,10,12,4,14,6,3,11,1,9,15,7,13,5);
      vec2 packPower(float value){
        int v=int(round(clamp(value,0.,1.)*65535.));
        return vec2(v/256,v%256)/255.;
      }
      vec3 watermarkAt(ivec2 p){
        if(tileScale==1.) return texelFetch(residual,p%256,0).rgb;
        vec2 uv=(vec2(p)+.5)/(256.*tileScale);
        if(floatLinear) return texture(residual,uv).rgb;
        vec2 q=uv*256.-.5;
        ivec2 i=ivec2(floor(q))+256;
        vec2 f=fract(q);
        vec3 a=mix(texelFetch(residual,i%256,0).rgb,
          texelFetch(residual,(i+ivec2(1,0))%256,0).rgb,f.x);
        vec3 b=mix(texelFetch(residual,(i+ivec2(0,1))%256,0).rgb,
          texelFetch(residual,(i+ivec2(1,1))%256,0).rgb,f.x);
        return mix(a,b,f.y);
      }
      void main(){
        ivec2 pos=ivec2(gl_FragCoord.xy);
        ivec2 p=ivec2(pos.x,dims.y-1-pos.y);
        if(pass!=0){
          vec2 offset=vec2((pos.y*37+pos.x*17)%61,(pos.x*21+pos.y*11)%59)/vec2(61.,59.);
          p=clamp(ivec2((vec2(pos)+offset)*vec2(dims)/64.),ivec2(0),dims-1);
        }
        vec3 pixel=texelFetch(source,p,0).rgb;
        float y=dot(pixel,luma), sum=0., squares=0.;
        for(int j=-1;j<=1;j++) for(int i=-1;i<=1;i++){
          float v=dot(texelFetch(source,clamp(p+ivec2(i,j),ivec2(0),dims-1),0).rgb,luma);
          sum+=v; squares+=v*v;
        }
        float deviation=sqrt(max(0.,squares/9.-(sum/9.)*(sum/9.)));
        float midtone=clamp(y/.18,0.,1.)*clamp((1.-y)/.18,0.,1.);
        float mask=.15+midtone*(.10+1.10*clamp((deviation-.015)/.024,0.,1.));
        float perceptual=pow(mask,1.65);
        vec3 carrier=watermarkAt(p)*perceptual;
        float threshold=(float(bayer[(p.y%4)*4+p.x%4])-7.5)/16.;
        vec3 marked=clamp(pixel+floor(carrier*strength*255.+threshold+.5)/255.,0.,1.);
        if(pass!=0){
          vec3 delta=pass==1?carrier:marked-pixel;
          float scale=pass==1?512.:128.;
          result=vec4(packPower(perceptual*perceptual*.35),packPower(dot(delta,delta)*scale/3.));
          return;
        }
        vec3 map=mix(vec3(.2,.13,.45),vec3(.37,1.,.67),(mask-.15)/1.20);
        result=vec4(inspect?mix(pixel,map,.56):marked,1.);
      }`;
    const program = gl.createProgram();
    for (const [kind, text] of [[gl.VERTEX_SHADER, vertex], [gl.FRAGMENT_SHADER, fragment]]) {
      const shader = gl.createShader(kind);
      gl.shaderSource(shader, text);
      gl.compileShader(shader);
      if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(shader));
      gl.attachShader(program, shader);
    }
    gl.linkProgram(program);
    if (!gl.getProgramParameter(program, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(program));
    gl.useProgram(program);
    gl.disable(gl.DITHER);
    const uniforms = Object.fromEntries(['source', 'residual', 'dims', 'strength', 'tileScale', 'floatLinear', 'inspect', 'pass'].map(name => [name, gl.getUniformLocation(program, name)]));
    const floatLinear = Boolean(gl.getExtension('OES_texture_float_linear'));
    const textures = [gl.createTexture(), gl.createTexture()];
    textures.forEach((texture, index) => {
      gl.activeTexture(gl.TEXTURE0 + index);
      gl.bindTexture(gl.TEXTURE_2D, texture);
      const filter = index && floatLinear ? gl.LINEAR : gl.NEAREST;
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, filter);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, filter);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, index ? gl.REPEAT : gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, index ? gl.REPEAT : gl.CLAMP_TO_EDGE);
    });
    gl.pixelStorei(gl.UNPACK_COLORSPACE_CONVERSION_WEBGL, gl.NONE);
    gl.uniform1i(uniforms.source, 0);
    gl.uniform1i(uniforms.residual, 1);
    gl.uniform1i(uniforms.floatLinear, Number(floatLinear));
    const probe = gl.createFramebuffer();
    gl.activeTexture(gl.TEXTURE2);
    gl.bindTexture(gl.TEXTURE_2D, gl.createTexture());
    gl.texStorage2D(gl.TEXTURE_2D, 1, gl.RGBA8, 64, 64);
    const probeTexture = gl.getParameter(gl.TEXTURE_BINDING_2D);
    gl.bindFramebuffer(gl.FRAMEBUFFER, probe);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, probeTexture, 0);
    if (gl.checkFramebufferStatus(gl.FRAMEBUFFER) !== gl.FRAMEBUFFER_COMPLETE) throw new Error('Cinema calibration buffer unavailable');
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    const sample = new Uint8Array(64 * 64 * 4);
    function probePower(pass, gain) {
      gl.uniform1i(uniforms.pass, pass);
      gl.uniform1f(uniforms.strength, gain);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
      gl.readPixels(0, 0, 64, 64, gl.RGBA, gl.UNSIGNED_BYTE, sample);
      let maskPower = 0, carrierPower = 0;
      for (let i = 0; i < sample.length; i += 4) {
        maskPower += sample[i] * 256 + sample[i + 1];
        carrierPower += sample[i + 2] * 256 + sample[i + 3];
      }
      const divisor = 4096 * 65535;
      return [maskPower / (divisor * .35), carrierPower / (divisor * (pass === 1 ? 512 : 128))];
    }
    function setTile(values) {
      gl.activeTexture(gl.TEXTURE1);
      gl.bindTexture(gl.TEXTURE_2D, textures[1]);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGB32F, 256, 256, 0, gl.RGB, gl.FLOAT, values);
    }
    setTile(new Float32Array(3 * 256 * 256));
    return {
      setTile,
      draw() {
        gl.activeTexture(gl.TEXTURE0);
        gl.bindTexture(gl.TEXTURE_2D, textures[0]);
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, raw);
        gl.uniform2i(uniforms.dims, output.width, output.height);
        gl.uniform1f(uniforms.tileScale, Number($('cinema-tile-scale').value));
        const rms = 10 ** (-targets[$('cinema-strength').value] / 20);
        gl.bindFramebuffer(gl.FRAMEBUFFER, probe);
        gl.viewport(0, 0, 64, 64);
        const [maskPower, carrierPower] = probePower(1, 0);
        const maskRms = Math.max(.25, Math.sqrt(maskPower));
        const normalizedRms = Math.sqrt(carrierPower) / maskRms;
        let gain = normalizedRms > 1e-8 ? rms / (normalizedRms * maskRms) : 0;
        if (gain > 0) {
          const [, actual] = probePower(2, gain);
          if (actual > 0) gain *= rms / Math.sqrt(actual);
        }
        gl.bindFramebuffer(gl.FRAMEBUFFER, null);
        gl.viewport(0, 0, output.width, output.height);
        gl.uniform1i(uniforms.pass, 0);
        gl.uniform1f(uniforms.strength, gain);
        gl.uniform1i(uniforms.inspect, Number($('cinema-mask').checked));
        gl.drawArrays(gl.TRIANGLES, 0, 3);
      },
    };
  }

  const linear = Float64Array.from({length: 256}, (_, i) => {
    const v = i / 255;
    return v <= .04045 ? v / 12.92 : ((v + .055) / 1.055) ** 2.4;
  });
  const labPivot = value => value > .008856 ? Math.cbrt(value) : 7.787 * value + 16 / 116;
  const lum = (a, i) => (.2126 * a[i] + .7152 * a[i + 1] + .0722 * a[i + 2]) / 255;
  function lab(a, index) {
    const r = linear[a[index]], g = linear[a[index + 1]], b = linear[a[index + 2]];
    const x = labPivot((.4124564 * r + .3575761 * g + .1804375 * b) / .95047);
    const y = labPivot(.2126729 * r + .7151522 * g + .072175 * b);
    const z = labPivot((.0193339 * r + .119192 * g + .9503041 * b) / 1.08883);
    return [116 * y - 16, 500 * (x - y), 200 * (y - z)];
  }
  const gaussian = [];
  for (let y = -5; y <= 5; y++) for (let x = -5; x <= 5; x++) gaussian.push([x, y, Math.exp(-(x*x + y*y) / 4.5)]);
  const totalWeight = gaussian.reduce((sum, cell) => sum + cell[2], 0);

  function sampleQuality() {
    const {width, height} = output;
    const before = painter.getImageData(0, 0, width, height).data;
    const after = new Uint8Array(width * height * 4);
    gl.readPixels(0, 0, width, height, gl.RGBA, gl.UNSIGNED_BYTE, after);
    const indexA = (x, y) => (y * width + x) * 4;
    const indexB = (x, y) => ((height - 1 - y) * width + x) * 4;
    let mse = 0, e = 0, pixels = 0, ssim = 0, patches = 0;
    for (let row = 0; row < Math.floor(height / 8); row++) for (let col = 0; col < Math.floor(width / 8); col++) {
      const x = 8 * col + ((13 * row + 3 * col) % 8), y = 8 * row + ((7 * row + 11 * col) % 8);
      const a = indexA(x, y), b = indexB(x, y);
      for (let i = 0; i < 3; i++) mse += ((before[a + i] - after[b + i]) / 255) ** 2;
      const left = lab(before, a), right = lab(after, b);
      e += Math.hypot(left[0]-right[0], left[1]-right[1], left[2]-right[2]);
      pixels++;
    }
    for (let y = 12; y < height - 5; y += 32) for (let x = 12; x < width - 5; x += 32) {
      let a = 0, b = 0, aa = 0, bb = 0, ab = 0;
      for (const [dx, dy, weight] of gaussian) {
        const first = lum(before, indexA(x+dx, y+dy)), second = lum(after, indexB(x+dx, y+dy));
        const w = weight / totalWeight;
        a += w * first; b += w * second; aa += w * first * first; bb += w * second * second; ab += w * first * second;
      }
      ssim += ((2*a*b+.0001)*(2*(ab-a*b)+.0009))/((a*a+b*b+.0001)*(aa-a*a+bb-b*b+.0009));
      patches++;
    }
    $('cinema-psnr').textContent = mse ? `${(-10 * Math.log10(mse / (3*pixels))).toFixed(1)} dB` : '∞';
    $('cinema-ssim').textContent = (ssim / Math.max(1, patches)).toFixed(4);
    $('cinema-delta').textContent = (e / Math.max(1, pixels)).toFixed(3);
  }

  function render(now) {
    requestAnimationFrame(render);
    if (!renderer || video.readyState < 2 || (lastTime === video.currentTime && !dirty)) return;
    lastTime = video.currentTime;
    dirty = false;
    const previewLimit = Number($('cinema-tile-scale').value) === 2 ? 1920 : 960;
    const scale = Math.min(1, previewLimit / Math.max(video.videoWidth, video.videoHeight));
    const full = document.fullscreenElement === stage;
    const rect = stage.getBoundingClientRect();
    const width = Math.max(2, full ? Math.round(rect.width * devicePixelRatio) : Math.round(video.videoWidth * scale / 2) * 2);
    const height = Math.max(2, full ? Math.round(rect.height * devicePixelRatio) : Math.round(video.videoHeight * scale / 2) * 2);
    if (raw.width !== width || raw.height !== height) {
      raw.width = output.width = width;
      raw.height = output.height = height;
    }
    const fit = full && $('cinema-cover').checked ? Math.max : Math.min;
    const ratio = fit(width / video.videoWidth, height / video.videoHeight);
    const w = video.videoWidth * ratio, h = video.videoHeight * ratio;
    painter.fillStyle = '#000';
    painter.fillRect(0, 0, width, height);
    painter.drawImage(video, (width - w) / 2, (height - h) / 2, w, h);
    renderer.draw();
    if (!full && minute !== undefined && !$('cinema-mask').checked && now - lastMetrics > 1000) {
      sampleQuality();
      lastMetrics = now;
    }
  }

  async function selectPreset() {
    tileRequest?.abort();
    const active = new AbortController();
    tileRequest = active;
    minute = undefined;
    renderer?.setTile(new Float32Array(3 * 256 * 256));
    dirty = true;
    fullscreen.disabled = true;
    $('cinema-export').disabled = true;
    try {
      const {user_id, machine_name} = presets[$('cinema-preset').value];
      const params = new URLSearchParams({user_id, machine_name, format: 'f32'});
      const response = await fetch(`/api/tile?${params}`, {signal: active.signal});
      if (!response.ok) throw new Error('Could not load the cinema watermark tile.');
      const tile = new Float32Array(await response.arrayBuffer());
      if (active !== tileRequest) return;
      if (tile.length !== 3 * 256 * 256) throw new Error('Unexpected watermark tile size.');
      minute = response.headers.get('X-Timestamp-Min') ?? undefined;
      renderer?.setTile(tile);
      fullscreen.disabled = !renderer || !stage.requestFullscreen;
      $('cinema-export').disabled = false;
      dirty = true;
      statusText(status, renderer ? 'Preview ready.' : 'WebGL2 is unavailable. Server export is ready.');
    } catch (error) {
      if (error.name !== 'AbortError') statusText(status, error.message, true);
    }
  }

  function load(file) {
    if (file && !/\.(mp4|mov|webm)$/i.test(file.name)) {
      statusText(status, 'Choose an MP4, MOV, or WebM clip.', true);
      return;
    }
    if (sourceUrl) URL.revokeObjectURL(sourceUrl);
    sourceUrl = file ? URL.createObjectURL(file) : undefined;
    picked = file;
    video.src = sourceUrl ?? '/api/cinema/reference';
    $('cinema-title').textContent = file?.name ?? 'Night flyover · reference clip';
    $('cinema-reset').hidden = !file;
    lastTime = -1;
    dirty = true;
    video.play().catch(() => { $('cinema-play').textContent = 'Play'; });
  }

  $('cinema-play').addEventListener('click', () => video.paused ? video.play().catch(() => {}) : video.pause());
  video.addEventListener('loadeddata', () => { $('cinema-play').disabled = false; dirty = true; });
  video.addEventListener('play', () => { $('cinema-play').textContent = 'Pause'; });
  video.addEventListener('pause', () => { $('cinema-play').textContent = 'Play'; });
  video.addEventListener('error', () => statusText(status, 'The browser cannot preview this clip. Try server export or another file.', true));
  $('cinema-file').addEventListener('change', event => { if (event.target.files[0]) load(event.target.files[0]); });
  $('cinema-reset').addEventListener('click', () => { $('cinema-file').value = ''; load(); });
  const drop = stage;
  drop.addEventListener('dragover', event => { event.preventDefault(); drop.classList.add('drag'); });
  drop.addEventListener('dragleave', () => drop.classList.remove('drag'));
  drop.addEventListener('drop', event => { event.preventDefault(); drop.classList.remove('drag'); if (event.dataTransfer.files[0]) load(event.dataTransfer.files[0]); });
  $('cinema-preset').addEventListener('change', () => { if (presets) void selectPreset(); });
  $('cinema-strength').addEventListener('change', () => { dirty = true; });
  $('cinema-tile-scale').addEventListener('change', () => { dirty = true; });
  $('cinema-mask').addEventListener('change', () => {
    $('cinema-mask-warning').hidden = !$('cinema-mask').checked;
    dirty = true;
  });
  $('cinema-cover').addEventListener('change', () => { dirty = true; });
  window.addEventListener('resize', () => { dirty = true; });
  document.addEventListener('fullscreenchange', () => {
    if (document.fullscreenElement === stage) {
      $('cinema-mask').checked = false;
      $('cinema-mask-warning').hidden = true;
    }
    dirty = true;
  });
  async function toggleFullscreen() {
    if (fullscreen.disabled) return;
    try {
      if (document.fullscreenElement === stage) await document.exitFullscreen();
      else await stage.requestFullscreen();
    } catch {
      statusText(status, 'Fullscreen was unavailable in this browser session.', true);
    }
  }
  fullscreen.addEventListener('click', toggleFullscreen);
  document.addEventListener('keydown', event => {
    if (!event.repeat && !event.altKey && !event.ctrlKey && !event.metaKey && event.key.toLowerCase() === 'f'
        && !event.target.closest?.('input:not([type=checkbox]), textarea, [contenteditable]')) {
      event.preventDefault();
      void toggleFullscreen();
    }
  });

  $('cinema-export').addEventListener('click', async () => {
    const controls = [$('cinema-export'), $('cinema-preset'), $('cinema-strength'), $('cinema-tile-scale')];
    controls.forEach(control => { control.disabled = true; });
    $('cinema-result').hidden = true;
    statusText(status, 'Encoding and tracing the simulated camera clip.');
    const form = new FormData();
    form.append('preset', $('cinema-preset').value);
    form.append('profile', $('cinema-strength').value);
    form.append('tile_scale', $('cinema-tile-scale').value);
    if (minute !== undefined) form.append('timestamp_min', minute);
    if (picked) form.append('file', picked);
    try {
      const result = await postData('/api/cinema/simulate-leak', form);
      if (exportUrl) URL.revokeObjectURL(exportUrl);
      exportUrl = URL.createObjectURL(new Blob([Uint8Array.from(atob(result.clip_b64), x => x.charCodeAt(0))], {type: 'video/mp4'}));
      $('cinema-download').href = exportUrl;
      const {psnr_db, ssim, mean_delta_e} = result.quality;
      $('cinema-export-quality').textContent = `Pre-compression sample · PSNR ${psnr_db?.toFixed(2) ?? '∞'} dB · SSIM ${ssim.toFixed(4)} · mean ΔE ${mean_delta_e.toFixed(3)}`;
      renderVerdict($('cinema-verdict'), result.verdict, `data:image/png;base64,${result.verdict.preview_b64}`);
      $('cinema-result').hidden = false;
      statusText(status, 'Analysis complete.');
      $('cinema-result').scrollIntoView({block: 'nearest'});
    } catch (error) {
      statusText(status, error.message, true);
    } finally {
      controls.forEach(control => { control.disabled = false; });
    }
  });

  try { if (gl) renderer = createRenderer(); } catch (error) { console.warn('Cinema renderer:', error); }
  if (!renderer) { output.hidden = true; video.hidden = false; $('cinema-mask').disabled = true; }
  load();
  if (renderer) requestAnimationFrame(render);
  fetch('/api/cinema/presets').then(checkedJson).then(result => { presets = result; return selectPreset(); })
    .catch(error => statusText(status, error.message, true));
})();
