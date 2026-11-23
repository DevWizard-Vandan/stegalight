'use strict';

(() => {
  const WIDTH = 1280;
  const HEIGHT = 800;
  const metrics = [['Indicative EV', '₹2,450 cr', '8.6× FY26E EBITDA'], ['FY26E revenue', '₹1,180 cr', '+18.4% year over year'],
    ['FY26E EBITDA', '₹285 cr', '24.2% margin'], ['Net debt', '₹320 cr', '1.1× EBITDA']];
  const valuations = [['Base case', '8.6×', '₹2,450 cr', '₹2,130 cr'], ['Upside', '10.0×', '₹2,850 cr', '₹2,530 cr'],
    ['Downside', '7.5×', '₹2,138 cr', '₹1,818 cr'], ['Precedent deals', '9.2×', '₹2,622 cr', '₹2,302 cr']];
  const capTable = [['Founders', 54], ['Institutional', 32], ['Employee pool', 9], ['Other', 5]];
  let light = false;
  let tileReady = false;
  let simulating = false;
  let requestId = 0;
  let lastCapture;

  function dashboardSvg() {
    const [bg, panel, stroke, text, muted, accent] = light
      ? ['#eef3f6', '#fff', '#dbe4e9', '#132630', '#52707c', '#00836a']
      : ['#17202b', '#202b38', '#344757', '#ebf4f7', '#9db4c0', '#64e8c2'];
    const rect = (x, y, w, h, fill = panel, outline = stroke, radius = 12) =>
      `<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="${radius}" fill="${fill}" stroke="${outline}"/>`;
    const label = (x, y, value, size = 16, color = text, weight = 500) =>
      `<text x="${x}" y="${y}" fill="${color}" font-size="${size}" font-weight="${weight}">${value}</text>`;
    const horizontal = (x1, x2, y) => `<path d="M${x1} ${y}H${x2}" stroke="${stroke}"/>`;
    const trend = [[84, 462], [191, 439], [298, 446], [405, 405], [512, 385], [619, 350], [726, 314]];
    return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${WIDTH} ${HEIGHT}" role="img" aria-labelledby="helios-title" font-family="system-ui,Segoe UI,sans-serif">
      <title id="helios-title">Project Helios — Q4 M&amp;A confidential data room, financial dashboard</title>
      ${rect(0, 0, WIDTH, HEIGHT, bg, 'none', 0)}
      ${rect(0, 0, WIDTH, 116, panel, 'none', 0)}
      ${label(32, 35, 'PROJECT HELIOS / TRANSACTION OVERVIEW', 13, accent, 700)}
      ${label(32, 81, 'Q4 M&amp;A Confidential Data Room', 36, text, 700)}
      ${label(1054, 49, 'RESTRICTED ACCESS', 13, accent, 700)}
      ${label(1054, 76, 'Working group · Q4 FY26', 14, muted)}
      ${metrics.map(([title, value, note], i) => {
        const x = 32 + 308 * i;
        return rect(x, 140, 292, 102) + label(x + 16, 168, title, 14, muted) +
          label(x + 16, 200, value, 25, text, 720) + label(x + 16, 224, note, 13, accent);
      }).join('')}
      ${rect(32, 260, 752, 267)}${label(52, 292, 'Revenue trajectory', 18, text, 680)}
      ${label(636, 292, '₹ crore · FY20–26E', 13, muted)}
      ${[320, 357, 394, 431, 468].map(y => horizontal(74, 752, y)).join('')}
      <path d="M${trend.map(point => point.join(' ')).join(' L')} L726 469H84Z" fill="${accent}" fill-opacity=".13"/>
      <polyline points="${trend.map(point => point.join(',')).join(' ')}" fill="none" stroke="${accent}" stroke-width="3"/>
      ${trend.map(([x, y], i) => `<circle cx="${x}" cy="${y}" r="4" fill="${accent}"/>` + label(x - 14, 500, `FY${20 + i}${i === 6 ? 'E' : ''}`, 12, muted)).join('')}
      ${rect(804, 260, 444, 267)}${label(824, 292, 'Capitalization breakdown', 18, text, 680)}
      ${capTable.map(([name, pct], i) => {
        const y = 332 + 46 * i;
        return label(824, y, name, 14, muted) + label(1190, y, `${pct}%`, 14) +
          rect(824, y + 8, 404, 6, stroke, 'none', 3) + rect(824, y + 8, 404 * pct / 100, 6, accent, 'none', 3);
      }).join('')}
      ${rect(32, 545, 1216, 217)}${label(52, 576, 'Valuation scenarios', 18, text, 680)}
      ${['Scenario', 'EV / EBITDA', 'Enterprise value', 'Equity value'].map((v, i) => label(52 + i * 300, 610, v, 14, muted, 650)).join('')}
      ${valuations.map((row, i) => {
        const y = 640 + 30 * i;
        return horizontal(52, 1228, y - 17) + row.map((value, column) => label(52 + column * 300, y, value, 14, column === 0 ? text : muted)).join('');
      }).join('')}
    </svg>`;
  }

  function renderDashboard() {
    // The live SVG is also the source of the exported capture.
    $('dashboard').innerHTML = dashboardSvg();
  }

  function renderGain() {
    const gains = StegaLight.getChannelGains().map(value => value.toFixed(2));
    $('gain-value').value = 'RGB gain ' + gains.join(' / ');
  }

  function updatePreview() {
    const preview = $('tile-preview');
    const url = tileReady && $('show-tile').checked ? StegaLight.getTilePreviewDataUrl() : null;
    preview.hidden = !url;
    if (url) preview.src = url;
  }

  function reportState(ready, message, error = false) {
    tileReady = ready;
    $('simulate').disabled = !ready || simulating;
    statusText($('dock-status'), message, error);
    updatePreview();
  }

  async function changePayload() {
    const selected = $('employee').value;
    const id = ++requestId;
    $('custom-field').hidden = selected !== 'custom';
    const user = selected === 'custom' ? $('custom-id').valueAsNumber : Number(selected);
    reportState(false, 'Updating optical tile…');
    StegaLight.setVisible(false);
    try {
      await StegaLight.setPayload({userId: user, machineName: $('machine').value});
      if (id !== requestId) return;
      StegaLight.setVisible($('visible').checked);
      reportState(true, 'Optical tile ready');
    } catch (error) {
      if (id === requestId) reportState(false, error.message, true);
    }
  }

  async function captureDashboard() {
    const svg = dashboardSvg().replace('<svg ', `<svg width="${WIDTH}" height="${HEIGHT}" `);
    const url = URL.createObjectURL(new Blob([svg], {type: 'image/svg+xml'}));
    try {
      const image = new Image();
      image.src = url;
      await image.decode();
      const canvas = node('canvas');
      canvas.width = WIDTH;
      canvas.height = HEIGHT;
      canvas.getContext('2d').drawImage(image, 0, 0);
      return canvas;
    } finally {
      URL.revokeObjectURL(url);
    }
  }

  async function simulate() {
    const tile = StegaLight.getTileSnapshot();
    if (!tile) return;
    simulating = true;
    $('simulate').disabled = true;
    statusText($('dock-status'), 'Preparing and decoding capture…');
    const strength = $('visible').checked ? Number($('strength').value) : 0;
    const jpeg = $('jpeg').checked;
    const theme = light ? 'light' : 'dark';
    const tileScale = Number($('demo-tile-scale').value);
    try {
      const dashboard = await captureDashboard();
      let marked = StegaLight.compositeCanvas(dashboard, tile, strength, {theme, tileScale});
      if (jpeg) {
        const crop = node('canvas');
        crop.width = Math.round(marked.width * .75);
        crop.height = Math.round(marked.height * .75);
        crop.getContext('2d').drawImage(marked, -(marked.width - crop.width) / 2, -(marked.height - crop.height) / 2);
        marked = crop;
      }
      const blob = await canvasBlob(marked, jpeg ? 'image/jpeg' : 'image/png', .60);
      const name = `helios-simulated-leak.${jpeg ? 'jpg' : 'png'}`;
      const url = URL.createObjectURL(blob);
      if (lastCapture) URL.revokeObjectURL(lastCapture);
      lastCapture = url;
      $('simulation').hidden = false;
      $('verdict').replaceChildren(node('p', 'Decoding captured dashboard…', 'hint'));
      $('download').href = url;
      $('download').download = name;
      $('download').hidden = false;
      const form = new FormData();
      form.append('file', blob, name);
      const result = await postData('/api/decode', form);
      renderVerdict($('verdict'), result, url);
      statusText($('dock-status'), result.detected ? 'Watermark verified' : 'Watermark not detected');
    } catch (error) {
      statusText($('dock-status'), error.message, true);
      $('verdict').replaceChildren(node('p', error.message, 'error'));
    } finally {
      simulating = false;
      $('simulate').disabled = !tileReady;
    }
  }

  $('theme').addEventListener('click', () => {
    light = !light;
    document.body.classList.toggle('light', light);
    $('theme').setAttribute('aria-pressed', String(light));
    $('theme').textContent = light ? 'Dark mode' : 'Light mode';
    StegaLight.setTheme(light ? 'light' : 'dark');
    renderGain();
    renderDashboard();
  });
  for (const id of ['employee', 'machine', 'custom-id']) $(id).addEventListener('change', changePayload);
  $('strength').addEventListener('input', () => {
    const strength = Number($('strength').value);
    $('strength-value').value = `${strength.toFixed(1)}×`;
    StegaLight.setStrength(strength);
    renderGain();
  });
  $('visible').addEventListener('change', () => StegaLight.setVisible(tileReady && $('visible').checked));
  $('demo-tile-scale').addEventListener('change', () => StegaLight.setTileScale(Number($('demo-tile-scale').value)));
  $('temporal').addEventListener('change', () => StegaLight.setTemporalMode($('temporal').checked));
  $('show-tile').addEventListener('change', updatePreview);
  $('simulate').addEventListener('click', simulate);
  renderDashboard();
  StegaLight.init({userId: 4829, machineName: 'BLR-FIN-09', strength: 1, theme: 'dark', refreshSeconds: 60,
    tileScale: Number($('demo-tile-scale').value)}).then(() => {
    renderGain();
    if (!requestId) reportState(true, 'Optical tile ready');
  }).catch(error => {
    if (!requestId) reportState(false, error.message, true);
  });
})();
