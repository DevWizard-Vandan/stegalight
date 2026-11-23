'use strict';

(() => {
  const canvas = $('pro-packet');
  const context = canvas.getContext('2d');
  const tabs = [$('pro-send-tab'), $('pro-receive-tab')];
  const video = $('pro-camera-preview');
  let sending = null;
  let loop;
  let receiving = false;
  let camera = null;
  let cameraRequest = 0;
  let urls = [];

  function auditRows(list, rows) {
    list.replaceChildren(...rows.flatMap(([label, value]) => [node('dt', label), node('dd', String(value))]));
    list.hidden = false;
  }

  function metadata(transfer) {
    return [['Session ID', transfer.session_id], ['Filename', transfer.filename],
      ['Size', `${transfer.byte_size} bytes`], ['SHA-256', transfer.sha256]];
  }

  function updateSendControls() {
    $('pro-play').disabled = Boolean(sending) || !$('pro-approved').checked ||
      (!$('pro-file').files.length && !$('pro-text').value.length);
    $('pro-stop').disabled = !sending;
  }

  function canReceive() {
    $('pro-recover').disabled = receiving || Boolean(camera) || !$('pro-captures').files.length;
    $('pro-camera-start').disabled = receiving || Boolean(camera);
  }

  function stopTransfer() {
    sending?.abort();
    sending = null;
    clearInterval(loop);
    for (const id of ['pro-active', 'pro-packet', 'pro-packet-caption']) $(id).hidden = true;
    updateSendControls();
  }

  function stopCamera() {
    cameraRequest++;
    const active = camera;
    camera = null;
    if (active) {
      clearTimeout(active.timer);
      active.socket.close();
      active.stream.getTracks().forEach(track => track.stop());
    }
    video.srcObject = null;
    video.hidden = $('pro-camera-stop').hidden = true;
    canReceive();
  }

  function switchTab(index) {
    tabs.forEach((tab, i) => {
      const active = i === index;
      tab.setAttribute('aria-selected', String(active));
      tab.tabIndex = active ? 0 : -1;
      $(tab.getAttribute('aria-controls')).hidden = !active;
    });
    if (index === 1) stopTransfer();
    else stopCamera();
  }

  for (const [index, tab] of tabs.entries()) {
    tab.addEventListener('click', () => switchTab(index));
    tab.addEventListener('keydown', event => {
      if (!['ArrowLeft', 'ArrowRight', 'Home', 'End'].includes(event.key)) return;
      event.preventDefault();
      const next = event.key === 'Home' ? 0 : event.key === 'End' ? 1 : 1 - index;
      switchTab(next);
      tabs[next].focus();
    });
  }

  $('bridge-mode').addEventListener('change', event => {
    const pro = event.target.value === 'pro';
    $('qr-mode').hidden = pro;
    $('pro-mode').hidden = !pro;
    if (!pro) {
      stopTransfer();
      stopCamera();
    }
  });

  async function transferInput() {
    const file = $('pro-file').files[0];
    const message = $('pro-text').value;
    if (file && message.length) throw new Error('Choose a file or enter text.');
    if (file) {
      if (file.size < 1 || file.size > 4096) throw new Error('Choose a file from 1 to 4096 bytes.');
      const bytes = new Uint8Array(await file.arrayBuffer());
      return {mode: 'pro', filename: file.name, file_b64: btoa(String.fromCharCode(...bytes))};
    }
    if (!message.length || new TextEncoder().encode(message).length > 4096) {
      throw new Error('Enter text from 1 to 4096 UTF-8 bytes.');
    }
    return {mode: 'pro', filename: 'message.txt', message};
  }

  $('pro-play').addEventListener('click', async () => {
    if (sending || !$('pro-approved').checked) return;
    const request = new AbortController();
    sending = request;
    updateSendControls();
    $('pro-send-audit').hidden = true;
    statusText($('pro-send-status'), 'Preparing optical packets.');
    try {
      const input = await transferInput();
      const response = await fetch('/api/optibridge/encode', {
        method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(input),
        signal: request.signal,
      });
      const result = await checkedJson(response);
      const images = await Promise.all(result.frames.map(async frame => {
        const image = new Image();
        image.src = `data:image/png;base64,${frame.png_b64}`;
        await image.decode();
        return image;
      }));
      if (sending !== request) return;
      canvas.width = images[0].width;
      canvas.height = images[0].height;
      const fps = Number($('pro-fps').value);
      const started = new Date().toISOString();
      function showRate(label, rate) {
        auditRows($('pro-send-audit'), [...metadata(result), ['Data / repair shards', `${result.data_shards} / ${result.repair_shards}`],
          [label, `${(rate * .008).toFixed(2)} kbps · ${rate.toFixed(1)} bytes/sec`], ['Started', started]]);
      }
      showRate('Estimated payload rate', result.byte_size * fps / images.length);
      for (const id of ['pro-active', 'pro-packet', 'pro-packet-caption']) $(id).hidden = false;
      let cycleStart = null;
      let index = 0;
      function renderPacket() {
        if (index === 0) {
          const now = performance.now();
          if (cycleStart !== null) showRate('Playback payload rate', result.byte_size * 1000 / Math.max(1, now - cycleStart));
          cycleStart = now;
        }
        context.drawImage(images[index], 0, 0);
        const repair = result.frames[index].shard_indices[0] >= result.data_shards;
        $('pro-packet-caption').textContent = `Frame ${index + 1} / ${images.length}${repair ? ' · Repair' : ''}`;
        index = (index + 1) % images.length;
      }
      statusText($('pro-send-status'), 'Playing the authorized transfer.');
      renderPacket();
      loop = setInterval(renderPacket, 1000 / fps);
    } catch (error) {
      if (sending === request) {
        stopTransfer();
        statusText($('pro-send-status'), error.message, true);
      }
    }
  });

  function fileLink(blob, name, label) {
    const link = node('a', label, 'button secondary');
    link.href = URL.createObjectURL(blob);
    urls.push(link.href);
    link.download = name;
    return link;
  }

  function showRecovery(result) {
    const root = $('pro-recovery');
    const verdict = node('div', undefined, 'verdict');
    const verified = result.integrity_verified;
    verdict.append(node('h3', verified ? 'SHA-256 VERIFIED' : 'FILE NOT VERIFIED'));
    if (!verified) {
      verdict.append(node('p', `${result.shards_received} usable shards received. Capture more of the packet cycle.`));
      root.replaceChildren(verdict);
      return;
    }
    const details = node('dl', undefined, 'bridge-audit');
    const rateLabels = {recording: 'Recording recovery rate', live_camera: 'Live payload rate', processing: 'Local processing rate'};
    const verifiedAt = new Date().toISOString();
    auditRows(details, [...metadata(result), ['Repaired shards', result.repaired_shards],
      [rateLabels[result.rate_basis], `${result.kbps} kbps · ${result.bytes_per_second} bytes/sec`], ['Verified', verifiedAt]]);
    const bytes = Uint8Array.from(atob(result.file_b64), char => char.charCodeAt(0));
    const download = fileLink(new Blob([bytes], {type: 'application/octet-stream'}), result.filename, 'Download verified file');
    const {file_b64, ...receipt} = result;
    const audit = fileLink(new Blob([JSON.stringify({...receipt, verified_at: verifiedAt}, null, 2)], {type: 'application/json'}),
      `optibridge-${result.session_id}.json`, 'Download verification receipt');
    const actions = node('div', undefined, 'actions');
    actions.append(download, audit);
    verdict.append(details, actions);
    root.replaceChildren(verdict);
  }

  function clearRecovery() {
    urls.forEach(url => URL.revokeObjectURL(url));
    urls = [];
    $('pro-recovery').replaceChildren();
  }

  async function receive(form) {
    receiving = true;
    canReceive();
    clearRecovery();
    statusText($('pro-receive-status'), 'Recovering optical packets.');
    form.append('mode', 'pro');
    try {
      const result = await postData('/api/optibridge/decode', form);
      showRecovery(result);
      statusText($('pro-receive-status'), 'Recovery complete');
    } catch (error) {
      statusText($('pro-receive-status'), error.message, true);
    } finally {
      receiving = false;
      canReceive();
    }
  }

  $('pro-camera-start').addEventListener('click', async () => {
    if (!window.isSecureContext || !navigator.mediaDevices?.getUserMedia || !window.WebSocket) {
      statusText($('pro-receive-status'), 'Camera capture needs browser support and a secure page. You can upload a recording here.', true);
      return;
    }
    const request = ++cameraRequest;
    let stream;
    $('pro-camera-start').disabled = true;
    try {
      stream = await navigator.mediaDevices.getUserMedia({video: {facingMode: {ideal: 'environment'},
        width: {ideal: 1920}, height: {ideal: 1080}, frameRate: {ideal: 30}}, audio: false});
      if (request !== cameraRequest) {
        stream.getTracks().forEach(track => track.stop());
        return;
      }
      clearRecovery();
      const url = new URL('/api/optibridge/live', location.href);
      url.protocol = location.protocol === 'https:' ? 'wss:' : 'ws:';
      const socket = new WebSocket(url);
      const active = {socket, stream};
      const frame = node('canvas');
      const pixels = frame.getContext('2d');
      function sendFrame() {
        if (camera !== active || socket.readyState !== WebSocket.OPEN) return;
        if (!video.videoWidth || video.readyState < 2) {
          active.timer = setTimeout(sendFrame, 80);
          return;
        }
        const scale = Math.min(1, 1600 / Math.max(video.videoWidth, video.videoHeight));
        frame.width = Math.round(video.videoWidth * scale);
        frame.height = Math.round(video.videoHeight * scale);
        pixels.drawImage(video, 0, 0, frame.width, frame.height);
        frame.toBlob(blob => {
          if (blob && camera === active && socket.readyState === WebSocket.OPEN) socket.send(blob);
        }, 'image/jpeg', .94);
      }
      socket.addEventListener('open', sendFrame);
      socket.addEventListener('message', event => {
        if (camera !== active) return;
        const result = JSON.parse(event.data);
        if (result.integrity_verified) {
          showRecovery(result);
          stopCamera();
          statusText($('pro-receive-status'), 'Camera transfer verified');
          return;
        }
        statusText($('pro-receive-status'), `${result.shards_received} usable shards · ${result.shard_kbps} kbps · ${result.shard_bytes_per_second} bytes/sec`);
        active.timer = setTimeout(sendFrame, 70);
      });
      socket.addEventListener('close', event => {
        if (camera !== active) return;
        stopCamera();
        const hint = event.code === 1000 ? 'The scan ended before verification.' : 'The live receiver connection closed.';
        statusText($('pro-receive-status'), `${hint} Scan again or upload a recording.`, true);
      });
      camera = active;
      video.srcObject = stream;
      video.hidden = $('pro-camera-stop').hidden = false;
      canReceive();
      statusText($('pro-receive-status'), 'Scanning for up to 30 seconds. Keep the visible matrix in frame.');
    } catch (error) {
      stream?.getTracks().forEach(track => track.stop());
      if (request === cameraRequest) statusText($('pro-receive-status'), error.message, true);
      canReceive();
    }
  });

  $('pro-camera-stop').addEventListener('click', () => {
    stopCamera();
    statusText($('pro-receive-status'), 'Camera stopped');
  });
  $('pro-captures').addEventListener('change', canReceive);
  $('pro-recover').addEventListener('click', () => {
    const captures = Array.from($('pro-captures').files);
    const videoFile = captures.some(file => file.type.startsWith('video/') || /\.(mp4|webm)$/i.test(file.name));
    if (videoFile && captures.length !== 1) {
      statusText($('pro-receive-status'), 'Select one video or a set of still images.', true);
      return;
    }
    const form = new FormData();
    captures.forEach(file => form.append(videoFile ? 'video' : 'files', file));
    void receive(form);
  });
  for (const id of ['pro-approved', 'pro-text', 'pro-file']) {
    $(id).addEventListener('input', () => {
      if (sending) stopTransfer();
      updateSendControls();
    });
  }
  $('pro-fps').addEventListener('input', () => {
    $('pro-fps-value').value = `${$('pro-fps').value} FPS`;
    if (sending) {
      stopTransfer();
      statusText($('pro-send-status'), 'Start a new transfer to use the selected speed.');
    }
  });
  $('pro-stop').addEventListener('click', () => {
    stopTransfer();
    statusText($('pro-send-status'), 'Transfer stopped');
  });
  window.addEventListener('pagehide', () => { stopCamera(); stopTransfer(); });
  updateSendControls();
  canReceive();
})();
