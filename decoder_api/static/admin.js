'use strict';

(() => {
  const dialog = $('admin-login');
  const count = 25;
  const next = new URLSearchParams(location.search).get('next');
  const certificate = /^\/api\/admin\/incidents\/SL-[0-9]{8}-[0-9]{4,}\/report$/;
  const allowedNext = path => path === '/verify-leak' || certificate.test(path || '');
  const reportPath = caseId => `/api/admin/incidents/${encodeURIComponent(caseId)}/report`;
  const timestamp = new Intl.DateTimeFormat(undefined, {dateStyle: 'medium', timeStyle: 'medium'});
  let query = new URLSearchParams();
  let offset = 0;
  let generation = 0;
  let tenantEnabled = false;

  function textCell(row, main, detail) {
    const cell = node('td', main);
    if (detail) cell.append(node('small', detail));
    row.append(cell);
    return cell;
  }

  function emptyRow(message, columns = 6) {
    const row = node('tr');
    const cell = textCell(row, message);
    cell.colSpan = columns;
    return row;
  }

  function fleetRow(device) {
    const row = node('tr');
    textCell(row).append(node('span', device.online ? 'ONLINE' : 'OFFLINE',
      device.online ? 'fleet-badge online' : 'fleet-badge'));
    textCell(row, device.display_name, `#${device.user_id}`);
    textCell(row, device.machine_name, device.os_user);
    textCell(row, !device.last_seen_utc ? 'Registered' : device.status === 'active' ? 'Active' : 'Paused',
      device.monitor_count == null ? '' : `${device.monitor_count} monitor${device.monitor_count === 1 ? '' : 's'}`);
    textCell(row, device.strength == null ? '—' : `${device.strength.toLocaleString(undefined, {
      minimumFractionDigits: 1, maximumFractionDigits: 2
    })}× · ${256 * device.tile_scale}px`, device.profile);
    textCell(row, device.last_seen_utc ? timestamp.format(new Date(device.last_seen_utc)) : '—');
    return row;
  }

  function incidentRow(record) {
    const row = node('tr');
    textCell(row, record.case_id, record.source_channel);
    textCell(row, timestamp.format(new Date(record.created_utc)), record.encoded_time_ist);
    textCell(row, `${record.display_name} · #${record.user_id}`, record.machine_name);
    const digest = node('div', undefined, 'digest');
    const hash = node('code', `${record.file_sha256.slice(0, 16)}…`);
    hash.title = record.file_sha256;
    const copy = node('button', 'Copy', 'secondary');
    copy.type = 'button';
    copy.setAttribute('aria-label', `Copy SHA-256 for ${record.case_id}`);
    copy.addEventListener('click', async () => {
      try {
        await navigator.clipboard.writeText(record.file_sha256);
        statusText($('admin-status'), `SHA-256 copied for ${record.case_id}`);
      } catch {
        hash.textContent = record.file_sha256;
        statusText($('admin-status'), 'Select the full digest to copy it.');
      }
    });
    digest.append(hash, copy);
    textCell(row).append(digest);
    textCell(row, `${record.pilot_zscore?.toFixed(2) ?? '—'} / ${record.hamming_distance ?? '—'}`);
    const report = node('a', 'View / Export Evidence PDF', 'button secondary report-link');
    report.href = reportPath(record.case_id);
    report.target = '_blank';
    report.rel = 'noopener';
    const bundle = node('a', 'Export Signed JSON Bundle', 'button secondary report-link');
    bundle.href = `/api/admin/incidents/${encodeURIComponent(record.case_id)}/bundle`;
    bundle.download = `${record.case_id}-evidence-bundle.json`;
    const actions = node('div', undefined, 'digest');
    actions.append(report, bundle);
    textCell(row).append(actions);
    return row;
  }

  function lock() {
    generation++;
    $('admin-content').hidden = true;
    $('admin-logout').hidden = true;
    $('seat-token').value = '';
    $('seat-token-field').hidden = true;
    statusText($('admin-status'), 'Admin sign-in required');
    if (!dialog.open) dialog.showModal();
  }

  async function refresh() {
    if (dialog.open) return;
    const request = ++generation;
    const params = new URLSearchParams(query);
    params.set('limit', count);
    params.set('offset', offset);
    try {
      const [fleetRes, casesRes, allRes, tamperRes, webhookRes] = await Promise.all([
        fetch('/api/admin/fleet'), fetch(`/api/admin/incidents?${params}`),
        query.size ? fetch('/api/admin/incidents?limit=1') : null,
        fetch('/api/admin/tamper-events'), fetch('/api/admin/webhooks')
      ]);
      if (request !== generation) return;
      if ([fleetRes, casesRes, allRes, tamperRes, webhookRes].some(response => response?.status === 401)) return lock();
      const [fleet, cases, all, tamper, webhook] = await Promise.all([
        checkedJson(fleetRes), checkedJson(casesRes), allRes ? checkedJson(allRes) : null,
        checkedJson(tamperRes), checkedJson(webhookRes)
      ]);
      if (request !== generation) return;
      if (allowedNext(next)) {
        location.replace(next);
        return;
      }
      $('admin-content').hidden = false;
      $('admin-logout').hidden = !fleet.auth_enabled;
      tenantEnabled = fleet.tenant_seal_enabled;
      $('directory-form').elements.user_id.max = tenantEnabled ? 65535 : 16777215;
      $('active-kpi').textContent = fleet.summary.active_protected;
      const online = fleet.summary.online_now;
      $('online-detail').textContent = `${online} device${online === 1 ? '' : 's'} online`;
      $('fleet-kpi').textContent = fleet.summary.total_endpoints;
      $('cases-kpi').textContent = all?.total ?? cases.total;
      $('checkpoint-kpi').textContent = fleet.checkpoint.verified ? 'Verified' : 'Unverified';
      $('checkpoint-kpi').title = fleet.checkpoint.sha256 || '';
      $('fleet-rows').replaceChildren(...(fleet.endpoints.length ? fleet.endpoints.map(fleetRow) : [emptyRow('No registered devices')]));
      $('incident-rows').replaceChildren(...(cases.incidents.length ? cases.incidents.map(incidentRow) : [emptyRow('No matching cases')]));
      $('case-previous').disabled = offset === 0;
      $('case-next').disabled = offset + count >= cases.total;
      $('case-range').textContent = cases.total ? `${offset + 1}–${Math.min(offset + count, cases.total)} of ${cases.total}` : '';
      renderSecurity(tamper.events, webhook);
      statusText($('admin-status'), `Updated ${timestamp.format(new Date())}`);
    } catch (error) {
      if (request === generation) statusText($('admin-status'), error.message, true);
    }
  }

  function postJson(url, data) {
    return fetch(url, {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(data)});
  }

  function renderSecurity(events, webhook) {
    $('tamper-rows').replaceChildren(...(events.length ? events.map(record => {
      const row = node('tr');
      textCell(row, timestamp.format(new Date(record.utc_timestamp)), record.received_utc);
      textCell(row, record.machine_name, `#${record.user_id} · ${record.os_user}`);
      textCell(row, 'Worker terminated and restarted');
      textCell(row, record.exit_code);
      return row;
    }) : [emptyRow('No recorded tamper events', 4)]));
    $('webhook-test').disabled = !webhook.configured;
    $('webhook-current').textContent = webhook.configured
      ? `${webhook.destination_host} · ${webhook.signed ? 'Signed' : 'Unsigned'}` : 'No destination configured';
    $('delivery-rows').replaceChildren(...(webhook.deliveries.length ? webhook.deliveries.map(record => {
      const row = node('tr');
      textCell(row, timestamp.format(new Date(record.timestamp_utc)));
      textCell(row, record.event_type);
      textCell(row, `${record.success ? 'Delivered' : 'Failed'}${record.status_code ? ` · ${record.status_code}` : ''}`);
      textCell(row, `${record.latency_ms} ms`);
      return row;
    }) : [emptyRow('No delivery attempts', 4)]));
  }

  async function saveWebhook(data) {
    try {
      const res = await fetch('/api/admin/webhooks', {
        method: 'PUT', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(data)
      });
      if (res.status === 401) return lock();
      await checkedJson(res);
      $('webhook-form').reset();
      statusText($('webhook-status'), data.url ? 'Destination saved for this server process.' : 'Webhook disabled.');
      await refresh();
    } catch (error) {
      statusText($('webhook-status'), error.message, true);
    }
  }

  $('webhook-form').addEventListener('submit', event => {
    event.preventDefault();
    const data = Object.fromEntries(new FormData(event.currentTarget));
    if (!data.url.trim()) return statusText($('webhook-status'), 'Enter a destination URL or use Disable.', true);
    void saveWebhook({url: data.url, secret: data.secret || null, authorization: data.authorization || null});
  });
  $('webhook-disable').addEventListener('click', () => void saveWebhook({url: ''}));
  $('webhook-test').addEventListener('click', async () => {
    try {
      const res = await postJson('/api/admin/webhooks/test', {});
      if (res.status === 401) return lock();
      await checkedJson(res);
      statusText($('webhook-status'), 'Test alert queued.');
      await refresh();
    } catch (error) {
      statusText($('webhook-status'), error.message, true);
    }
  });

  dialog.addEventListener('cancel', event => event.preventDefault());
  $('login-form').addEventListener('submit', async event => {
    event.preventDefault();
    const input = $('admin-key');
    const button = event.currentTarget.querySelector('button[type="submit"]');
    button.disabled = true;
    try {
      await checkedJson(await postJson('/api/admin/login', {key: input.value}));
      statusText($('login-status'), '');
      dialog.close();
      await refresh();
    } catch (error) {
      statusText($('login-status'), error.message, true);
    } finally {
      input.value = '';
      button.disabled = false;
    }
  });
  $('directory-form').addEventListener('submit', async event => {
    event.preventDefault();
    const form = event.currentTarget;
    const data = Object.fromEntries(new FormData(form));
    data.user_id = Number(data.user_id);
    data.machine_name = data.machine_name.trim().toUpperCase();
    try {
      const response = await postJson('/api/admin/registry/register', data);
      if (response.status === 401) return lock();
      const registered = await checkedJson(response);
      statusText($('directory-status'), `Registered ${registered.machine_name} to ${registered.display_name}.`);
      if (tenantEnabled) {
        const tokenResponse = await postJson('/api/admin/registry/seat-token', {
          user_id: registered.user_id, machine_name: registered.machine_name
        });
        if (tokenResponse.status === 401) return lock();
        $('seat-token').value = (await checkedJson(tokenResponse)).tile_token;
        $('seat-token-field').hidden = false;
      }
      form.reset();
      await refresh();
    } catch (error) {
      statusText($('directory-status'), error.message, true);
    }
  });
  $('copy-seat-token').addEventListener('click', async () => {
    try {
      await navigator.clipboard.writeText($('seat-token').value);
      $('seat-token').value = '';
      $('seat-token-field').hidden = true;
      statusText($('directory-status'), 'Tile token copied.');
    } catch {
      statusText($('directory-status'), 'Clipboard unavailable. Retrieve the tile token through the admin API.', true);
    }
  });
  $('case-filter').addEventListener('submit', event => {
    event.preventDefault();
    query = new URLSearchParams();
    if ($('filter-user').value) query.set('user_id', $('filter-user').value);
    if ($('filter-machine').value.trim()) query.set('machine_name', $('filter-machine').value.trim());
    offset = 0;
    void refresh();
  });
  $('case-previous').addEventListener('click', () => { offset = Math.max(0, offset - count); void refresh(); });
  $('case-next').addEventListener('click', () => { offset += count; void refresh(); });
  $('admin-logout').addEventListener('click', async () => {
    try {
      await postJson('/api/admin/logout', {});
    } finally {
      lock();
    }
  });
  void refresh();
  setInterval(refresh, 15000);
})();
