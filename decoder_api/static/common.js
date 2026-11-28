'use strict';

const $ = id => document.getElementById(id);

async function postData(url, form, signal) {
  const response = await fetch(url, {method: 'POST', body: form, signal});
  return checkedJson(response);
}

async function checkedJson(response) {
  const result = await response.json();
  if (!response.ok) {
    const error = new Error(typeof result.detail === 'string' ? result.detail : `Request failed (${response.status})`);
    error.status = response.status;
    throw error;
  }
  return result;
}

function node(tag, content, className) {
  const element = document.createElement(tag);
  if (content !== undefined) element.textContent = content;
  if (className) element.className = className;
  return element;
}

function statusText(element, message, error = false) {
  element.textContent = message;
  element.classList.toggle('error', error);
}

function imageFigure(src, caption) {
  const figure = node('figure');
  const img = node('img');
  img.src = src;
  img.alt = caption;
  figure.append(node('figcaption', caption), img);
  return figure;
}

function renderVerdict(container, result, captureUrl) {
  const {detected, payload, metrics} = result;
  const report = node('article', undefined, detected ? 'verdict alert' : 'verdict');
  report.append(node('h3', detected ? 'LEAK CONFIRMED' : 'NO WATERMARK DETECTED'));
  if (result.crypto_status === 'invalid_signature') {
    report.append(node('p', 'The optical signal failed tenant authentication.'));
  }
  if (detected) {
    const identity = payload.preset ? payload.user_name : `User ID #${payload.user_id} (${payload.user_name})`;
    report.append(node('p', `${identity} | Machine ${payload.machine_name} | ${payload.formatted_time_ist}`));
    if (result.crypto_verified) report.append(node('strong', 'HMAC-SHA256 Authenticated Tenant Seal'));
    if (result.case_id) {
      const evidence = node('div', undefined, 'actions');
      const link = node('a', 'Download Forensic Evidence Certificate', 'button');
      link.href = `/api/admin/incidents/${encodeURIComponent(result.case_id)}/report`;
      link.target = '_blank';
      link.rel = 'noopener';
      evidence.append(node('strong', `Case ID ${result.case_id}`), link);
      report.append(evidence);
    }
  }
  const stats = node('dl');
  for (const [label, value] of Object.entries({
    'Pilot Z-score': metrics.pilot_zscore.toFixed(2),
    'Presence': `${(metrics.presence_probability * 100).toFixed(1)}%`,
    'In-band ratio': metrics.in_band_ratio.toFixed(2),
    'Hamming distance': metrics.hamming_distance ?? '—',
    'Confidence': `${metrics.confidence_pct.toFixed(1)}%`,
    'Matched scale': metrics.matched_scale == null ? '—' : `${metrics.matched_scale.toFixed(2)}×`,
    'Processing time': `${metrics.processing_ms} ms`,
    'Estimated tile period': metrics.estimated_tile_period_px == null ? '-' : `${metrics.estimated_tile_period_px.toFixed(1)} px`,
    'Rectified size': metrics.rectification_size_px?.join(' × ') ?? '-',
    'Decoder': metrics.decoder_mode,
    ...(metrics.display_fold == null ? {} : {
      'Full-display raster': metrics.display_fold.raster_size_px.join(' × '),
      'Folded blocks': `${metrics.display_fold.tiles_folded} (${metrics.display_fold.tile_equivalents.toFixed(2)} tile equivalents)`,
      'Fold Pilot Z-score': metrics.display_fold.pilot_zscore.toFixed(2),
      'Fold in-band ratio': metrics.display_fold.in_band_ratio.toFixed(2),
    }),
    ...(result.frames_sampled === undefined ? {} : {
      'Frames sampled': result.frames_sampled,
      'Frames registered': result.frames_registered,
      'Frames pooled': result.frames_pooled,
      'Temporal pilot SNR gain': result.temporal_snr_gain_db == null ? '-' : `${result.temporal_snr_gain_db.toFixed(2)} dB`,
    }),
  })) {
    const metric = node('div');
    metric.append(node('dt', label), node('dd', value));
    stats.append(metric);
  }
  const comparison = node('div', undefined, 'comparison');
  if (captureUrl) comparison.append(imageFigure(captureUrl, result.frames_sampled === undefined ? 'Uploaded image' : 'First video frame'));
  comparison.append(imageFigure(
    `data:image/png;base64,${result.residual_heatmap_b64}`,
    result.frames_pooled > 1 ? 'Accumulated optical residual' : detected ? 'Extracted optical residual' : 'Optical residual diagnostic',
  ));
  report.append(stats, comparison);
  container.replaceChildren(report);
}

function canvasBlob(canvas, type, quality) {
  return new Promise((resolve, reject) => {
    canvas.toBlob(blob => blob ? resolve(blob) : reject(new Error('Capture encoding failed')), type, quality);
  });
}
