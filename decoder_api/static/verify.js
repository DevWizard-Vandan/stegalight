'use strict';

(() => {
  const canvas = $('preview');
  const ctx = canvas.getContext('2d');
  const labels = ['TL', 'TR', 'BR', 'BL'];
  let photo;
  let image;
  let isVideo = false;
  let photoUrl;
  let selection = 0;
  let corners = [];
  let autoCorners = null;
  let dragging = null;
  let request = null;
  const fields = labels.map((label, i) => {
    const group = node('div');
    const coordinates = ['horizontal', 'vertical'].map((axis, j) => {
      const wrapper = node('label', `${label} ${axis}`);
      const input = node('input');
      Object.assign(input, {type: 'number', min: '0', max: '100', step: '0.1'});
      input.addEventListener('change', () => {
        if (!input.validity.valid || !Number.isFinite(input.valueAsNumber)) {
          input.value = (corners[i][j] * 100).toFixed(1);
          return;
        }
        corners[i][j] = input.valueAsNumber / 100;
        draw();
      });
      wrapper.append(input);
      group.append(wrapper);
      return input;
    });
    $('corner-controls').append(group);
    return coordinates;
  });

  function draw() {
    if (!image) return;
    ctx.drawImage(image, 0, 0, canvas.width, canvas.height);
    const manual = $('crop').checked;
    const outline = manual ? corners : autoCorners;
    if (!outline) return;
    const pixels = outline.map(([x, y]) => [x * (canvas.width - 1), y * (canvas.height - 1)]);
    const size = Math.max(5, canvas.width / 100);
    ctx.beginPath();
    ctx.moveTo(...pixels[0]);
    pixels.slice(1).forEach(point => ctx.lineTo(...point));
    ctx.closePath();
    ctx.strokeStyle = '#08120d';
    ctx.lineWidth = size * .55;
    ctx.stroke();
    ctx.strokeStyle = '#8dffe1';
    ctx.lineWidth = size * .26;
    ctx.stroke();
    if (!manual) return;
    pixels.forEach(([x, y], i) => {
      ctx.beginPath();
      ctx.arc(x, y, size, 0, 2 * Math.PI);
      ctx.fillStyle = '#8dffe1';
      ctx.fill();
      ctx.strokeStyle = '#08120d';
      ctx.stroke();
      ctx.font = `bold ${size * 1.55}px system-ui`;
      ctx.lineWidth = size * .31;
      ctx.strokeText(labels[i], x + size * 1.5, y - size * 1.1);
      ctx.fillText(labels[i], x + size * 1.5, y - size * 1.1);
      fields[i].forEach((input, j) => { input.value = (corners[i][j] * 100).toFixed(1); });
    });
  }

  async function choose(file) {
    if (!file) return;
    const id = ++selection;
    request?.abort();
    request = null;
    if (photoUrl) URL.revokeObjectURL(photoUrl);
    photo = image = undefined;
    $('preview-area').hidden = true;
    $('auto-screen').hidden = true;
    autoCorners = null;
    isVideo = file.type.startsWith('video/') || /\.(mp4|mov|webm)$/i.test(file.name);
    $('crop').checked = false;
    $('crop-help').hidden = $('corner-controls').hidden = true;
    $('verdict').replaceChildren();
    statusText($('upload-status'), '');
    const url = URL.createObjectURL(file);
    photoUrl = url;
    corners = [[.12, .12], [.88, .12], [.88, .88], [.12, .88]];
    if (isVideo) {
      const clip = node('video');
      clip.preload = 'auto';
      clip.muted = true;
      clip.addEventListener('loadeddata', () => {
        if (id === selection && !image) showPreview(clip, clip.videoWidth, clip.videoHeight);
      }, {once: true});
      clip.src = url;
      photo = file;
      statusText($('upload-status'), `Analyzing ${file.name}`);
      void analyze();
      return;
    }
    const nextImage = new Image();
    nextImage.src = url;
    try {
      await nextImage.decode();
      if (id !== selection) return;
      photo = file;
      showPreview(nextImage, nextImage.naturalWidth, nextImage.naturalHeight);
      statusText($('decode-status'), file.name);
      void analyze();
    } catch {
      if (id !== selection) return;
      $('verdict').replaceChildren(node('p', 'Choose a readable PNG, JPEG, or WebP photo.', 'error'));
    }
  }

  function showPreview(media, width, height) {
    if (!width || !height) return;
    image = media;
    const factor = Math.min(1, 1000 / Math.max(width, height));
    canvas.width = Math.max(1, Math.round(width * factor));
    canvas.height = Math.max(1, Math.round(height * factor));
    $('preview-area').hidden = false;
    draw();
  }

  function relativePosition(event) {
    const rect = canvas.getBoundingClientRect();
    return [Math.min(1, Math.max(0, (event.clientX - rect.left - canvas.clientLeft) / canvas.clientWidth)),
      Math.min(1, Math.max(0, (event.clientY - rect.top - canvas.clientTop) / canvas.clientHeight))];
  }

  canvas.addEventListener('pointerdown', event => {
    if (!$('crop').checked || dragging !== null) return;
    const [x, y] = relativePosition(event);
    const distances = corners.map(([cx, cy]) => Math.hypot((cx - x) * canvas.clientWidth, (cy - y) * canvas.clientHeight));
    const closest = distances.indexOf(Math.min(...distances));
    if (distances[closest] > 28) return;
    dragging = {index: closest, pointer: event.pointerId};
    canvas.setPointerCapture(event.pointerId);
  });
  canvas.addEventListener('pointermove', event => {
    if (dragging?.pointer !== event.pointerId) return;
    corners[dragging.index] = relativePosition(event);
    draw();
  });
  canvas.addEventListener('lostpointercapture', () => { dragging = null; });
  $('crop').addEventListener('change', () => {
    if ($('crop').checked && autoCorners) corners = autoCorners.map(point => [...point]);
    $('auto-screen').hidden = !autoCorners || $('crop').checked;
    $('crop-help').hidden = $('corner-controls').hidden = !$('crop').checked;
    draw();
  });
  $('adjust-screen').addEventListener('click', () => {
    $('crop').checked = true;
    $('crop').dispatchEvent(new Event('change'));
    fields[0][0].focus();
  });
  $('photo').addEventListener('change', () => choose($('photo').files[0]));
  const drop = $('drop');
  drop.addEventListener('dragover', event => { event.preventDefault(); drop.classList.add('drag'); });
  drop.addEventListener('dragleave', () => drop.classList.remove('drag'));
  drop.addEventListener('drop', event => {
    event.preventDefault();
    drop.classList.remove('drag');
    choose(event.dataTransfer.files[0]);
  });
  async function analyze() {
    if (!photo || request) return;
    const id = selection;
    const controller = new AbortController();
    request = controller;
    const form = new FormData();
    form.append('file', photo);
    if ($('source-channel').value.trim()) form.append('source_channel', $('source-channel').value.trim());
    if ($('investigator-note').value.trim()) form.append('investigator_note', $('investigator-note').value.trim());
    // Submit normalized corners and let the server size the warp from the original pixels.
    if ($('crop').checked) form.append('quad_points', JSON.stringify(corners));
    $('decode').disabled = true;
    $('verdict').replaceChildren();
    statusText($('decode-status'), 'Analyzing capture…');
    try {
      const result = await postData(isVideo ? '/api/decode-video' : '/api/decode', form, controller.signal);
      if (id === selection) {
        const preview = isVideo ? `data:image/png;base64,${result.preview_b64}` : photoUrl;
        if (isVideo && !image) {
          const first = new Image();
          first.src = preview;
          await first.decode();
          if (id !== selection) return;
          showPreview(first, first.naturalWidth, first.naturalHeight);
        }
        if (result.crop_mode !== 'manual') {
          autoCorners = result.crop_mode === 'auto_screen' ? result.auto_quad : null;
          $('auto-screen').hidden = !autoCorners || $('crop').checked;
          draw();
        }
        renderVerdict($('verdict'), result, preview);
        statusText($('decode-status'), 'Analysis complete');
        statusText($('upload-status'), '');
      }
    } catch (error) {
      if (id === selection) {
        statusText($('decode-status'), error.message, true);
        statusText($('upload-status'), image ? '' : error.message, true);
        if (error.status === 401) {
          const prompt = node('article', undefined, 'verdict');
          prompt.append(node('h3', 'Admin sign-in required'),
            node('p', 'Sign in with the pilot admin key to run forensic decoding.'));
          const actions = node('div', undefined, 'actions');
          const link = node('a', 'Sign in to decode captures', 'button');
          link.href = '/admin?next=/verify-leak';
          actions.append(link);
          prompt.append(actions);
          $('verdict').replaceChildren(prompt);
        }
      }
    } finally {
      if (request === controller) {
        request = null;
        $('decode').disabled = !photo;
      }
    }
  }
  $('decode').addEventListener('click', analyze);
})();
