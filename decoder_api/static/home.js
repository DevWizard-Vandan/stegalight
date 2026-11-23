'use strict';

fetch('/api/health').then(response => {
  if (!response.ok) throw new Error('Model status unavailable');
  return response.json();
}).then(status => {
  document.querySelector('#device').textContent = status.device === 'cuda' ? `CUDA · ${status.device_name}` : 'CPU';
  document.querySelector('#checkpoint').textContent = status.checkpoint_sha256;
}).catch(() => {
  document.querySelector('#device').textContent = 'Model status unavailable';
  document.querySelector('#checkpoint').textContent = 'Unavailable';
});
