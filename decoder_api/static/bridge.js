'use strict';

(() => {
  const canvas = $('packet');
  const ctx = canvas.getContext('2d');
  ctx.imageSmoothingEnabled = false;
  const tabs = [$('send-tab'), $('receive-tab')];
  let frames = [];
  let index = 0;
  let timer;
  let busy = false;

  function switchTab(tab) {
    tabs.forEach(candidate => {
      const selected = candidate === tab;
      candidate.setAttribute('aria-selected', String(selected));
      candidate.tabIndex = selected ? 0 : -1;
      $(candidate.getAttribute('aria-controls')).hidden = !selected;
    });
    if (tab === tabs[1]) pause();
  }

  for (const [i, tab] of tabs.entries()) {
    tab.addEventListener('click', () => switchTab(tab));
    tab.addEventListener('keydown', event => {
      if (['ArrowLeft', 'ArrowRight', 'Home', 'End'].includes(event.key)) {
        event.preventDefault();
        const next = event.key === 'Home' ? tabs[0] : event.key === 'End' ? tabs[1] : tabs[1 - i];
        switchTab(next);
        next.focus();
      }
    });
  }

  function showPacket() {
    ctx.drawImage(frames[index], 0, 0);
    $('packet-caption').textContent = `Packet ${index + 1} / ${frames.length}`;
    index = (index + 1) % frames.length;
  }

  function pause() {
    window.clearInterval(timer);
    timer = undefined;
    $('pause').disabled = true;
  }

  function play() {
    pause();
    showPacket();
    timer = window.setInterval(showPacket, 1000 / Number($('fps').value));
    $('pause').disabled = false;
  }

  async function generate() {
    const response = await fetch('/api/optibridge/encode', {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({message: $('message').value, stream_id: Math.floor(Math.random() * 256)}),
    });
    const result = await checkedJson(response);
    frames = await Promise.all(result.frames.map(async ({png_b64}) => {
      const image = new Image();
      image.src = `data:image/png;base64,${png_b64}`;
      await image.decode();
      return image;
    }));
    index = 0;
    statusText($('send-status'), `${frames.length} packets ready`);
  }

  function showResult(result) {
    const report = node('div', undefined, 'verdict');
    report.append(node('h3', result.integrity_verified ? 'MESSAGE VERIFIED' : 'MESSAGE NOT VERIFIED'));
    report.append(node('p', `${result.chunks_received} / ${result.total_chunks} packets recovered`));
    const grid = node('div', undefined, 'packet-grid');
    for (let i = 0; i < result.total_chunks; i++) {
      const received = !result.missing_indices.includes(i);
      const chunk = node('span', `Chunk ${i} · ${received ? 'received' : 'missing'}`, received ? 'received' : '');
      grid.append(chunk);
    }
    report.append(grid);
    if (result.integrity_verified) {
      report.append(node('p', result.message_utf8 ?? result.message_hex));
    } else if (result.total_chunks && !result.missing_indices.length) {
      report.append(node('p', 'The recovered packets failed the integrity check.'));
    }
    $('recovery').replaceChildren(report);
  }

  async function sendAction(simulate) {
    if (busy) return;
    busy = $('play').disabled = $('simulate').disabled = $('recover').disabled = true;
    pause();
    statusText($('send-status'), 'Generating optical packets…');
    try {
      await generate();
      if (!simulate) {
        if (!$('transmit').hidden) play();
        return;
      }
      const scene = node('canvas');
      scene.width = 640;
      scene.height = 480;
      const g = scene.getContext('2d');
      const form = new FormData();
      for (let i = 0; i < frames.length; i++) {
        g.fillStyle = '#242f3c';
        g.fillRect(0, 0, scene.width, scene.height);
        g.drawImage(frames[i], 192, 112);
        form.append('files', await canvasBlob(scene, 'image/jpeg', .65), `packet-${i}.jpg`);
      }
      const result = await postData('/api/optibridge/decode', form);
      switchTab(tabs[1]);
      tabs[1].focus();
      showResult(result);
    } catch (error) {
      statusText($('send-status'), error.message, true);
    } finally {
      busy = $('play').disabled = $('simulate').disabled = false;
      $('recover').disabled = !$('captures').files.length;
    }
  }

  $('fps').addEventListener('input', () => {
    $('fps-value').value = `${$('fps').value} FPS`;
    if (timer !== undefined) play();
  });
  $('bridge-mode').addEventListener('change', pause);
  $('play').addEventListener('click', () => sendAction(false));
  $('pause').addEventListener('click', pause);
  $('simulate').addEventListener('click', () => sendAction(true));
  $('captures').addEventListener('change', () => { $('recover').disabled = busy || !$('captures').files.length; });
  $('recover').addEventListener('click', async () => {
    if (busy) return;
    const files = Array.from($('captures').files);
    const videos = files.filter(file => file.type.startsWith('video/') || /\.(mp4|webm)$/i.test(file.name));
    if (videos.length && files.length !== 1) {
      statusText($('receive-status'), 'Select several image frames or one video.', true);
      return;
    }
    const form = new FormData();
    files.forEach(file => form.append(videos.length ? 'video' : 'files', file));
    busy = $('recover').disabled = true;
    $('recovery').replaceChildren();
    statusText($('receive-status'), 'Recovering optical packets…');
    try {
      showResult(await postData('/api/optibridge/decode', form));
      statusText($('receive-status'), 'Packet recovery complete');
    } catch (error) {
      statusText($('receive-status'), error.message, true);
    } finally {
      busy = false;
      $('recover').disabled = !$('captures').files.length;
    }
  });
})();
