// Drawing and events for the battery fuel-gauge browser page.
// All computation lives in model.mjs; this file only handles the page.

import {
  addSensorErrors,
  countCharge,
  decodeDrives,
  kalmanGauge,
  makeCell,
  metricsAfter,
  readVoltage,
} from './model.mjs';

const MIN_SIGMA = 0.005;
const MAX_SIGMA = 10;
const SLIDER_MAX = 1000;
const AFTER_INDEX = 1800;
const SIGMA_WALK = 0.01;
const SIGMA_SOC0 = 0.3;

const COLORS = {
  card: '#ffffff',
  ink: '#14213a',
  soft: '#51607a',
  grid: '#e3e8ee',
  gauge: '#1558c0',
  band: 'rgba(21, 88, 192, 0.18)',
};

const GAUGE_LABELS = {
  count_charge: 'Count charge',
  read_voltage: 'Read voltage',
  textbook: 'Textbook Kalman',
  cautious: 'Cautious Kalman',
};

const els = {
  loadError: document.getElementById('load-error'),
  temperatureInputs: Array.from(document.querySelectorAll('input[name="temperature"]')),
  driveInputs: Array.from(document.querySelectorAll('input[name="drive"]')),
  gauge: document.getElementById('gauge'),
  toggleCautious: document.getElementById('toggle-cautious'),
  soc0: document.getElementById('soc0'),
  soc0Value: document.getElementById('soc0-value'),
  knows: document.getElementById('knows-temp'),
  trust: document.getElementById('trust'),
  trustValue: document.getElementById('trust-value'),
  markCautious: document.getElementById('mark-cautious'),
  statRms: document.getElementById('stat-rms'),
  statMax: document.getElementById('stat-max'),
  statClaim: document.getElementById('stat-claim'),
  claimUnit: document.getElementById('claim-unit'),
  statCoverage: document.getElementById('stat-coverage'),
  coverageUnit: document.getElementById('coverage-unit'),
  outcome: document.getElementById('outcome'),
  chart: document.getElementById('chart'),
  chartCaption: document.getElementById('chart-caption'),
};

const state = {
  model: null,
  drives: null,
  temperature: '-10C',
  driveName: 'HWGRADE1',
  gauge: 'textbook',
  soc0: 0.7,
  knowsTemperature: true,
  sigmaVoltage: 0.005,
  drive: null,
  estimate: null,
  sigma: null,
  metrics: null,
};

let resizeRaf = 0;

function isKalman(gauge = state.gauge) {
  return gauge === 'textbook' || gauge === 'cautious';
}

function activeModelKey() {
  return state.knowsTemperature ? state.temperature : '25C';
}

function activeEntry() {
  return state.model.temperatures[activeModelKey()];
}

function cautiousSigma() {
  return Number(activeEntry().effective_voltage_sigma);
}

function presetSigma(gauge) {
  if (gauge === 'cautious') return cautiousSigma();
  return MIN_SIGMA;
}

function sigmaFromSlider(value) {
  return MIN_SIGMA * (MAX_SIGMA / MIN_SIGMA) ** (value / SLIDER_MAX);
}

function sliderFromSigma(sigma) {
  const fraction = Math.log(sigma / MIN_SIGMA) / Math.log(MAX_SIGMA / MIN_SIGMA);
  return Math.min(SLIDER_MAX, Math.max(0, Math.round(fraction * SLIDER_MAX)));
}

function formatSigma(sigma) {
  if (sigma < 0.01) return `${sigma.toFixed(3)} V`;
  if (sigma < 0.1) return `${sigma.toFixed(3)} V`;
  return `${sigma.toFixed(2)} V`;
}

function formatPoints(fraction) {
  return (fraction * 100).toFixed(1);
}

function formatShare(share) {
  const percent = share * 100;
  if (percent >= 99.95) return '100';
  if (percent < 1) return percent.toFixed(2);
  return percent.toFixed(1);
}

function markPercent(sigma) {
  const fraction = Math.log(sigma / MIN_SIGMA) / Math.log(MAX_SIGMA / MIN_SIGMA);
  return Math.min(100, Math.max(0, fraction * 100));
}

function updateTrustDisplay() {
  const sigma = state.sigmaVoltage;
  els.trust.value = String(sliderFromSigma(sigma));
  els.trustValue.textContent = formatSigma(sigma);
  els.trust.disabled = !isKalman();
  const cautious = cautiousSigma();
  els.markCautious.textContent = `Cautious ${formatSigma(cautious)}`;
  const left = markPercent(cautious);
  els.markCautious.style.left = `${left}%`;
  els.markCautious.style.transform = left > 78 ? 'translateX(-100%)' : 'translateX(-50%)';
}

function updateControls() {
  const at25 = state.temperature === '25C';
  if (at25) {
    state.knowsTemperature = true;
  }
  els.knows.checked = state.knowsTemperature;
  els.knows.disabled = at25;
  els.soc0.value = String(Math.round(state.soc0 * 100));
  els.soc0Value.textContent = `${Math.round(state.soc0 * 100)} %`;
  els.gauge.value = state.gauge;
  els.toggleCautious.textContent =
    state.gauge === 'cautious' ? 'Show the textbook gauge' : 'Show the cautious gauge';
  updateTrustDisplay();
}

function compute() {
  const drive = state.drives[state.temperature][state.driveName];
  const sensor = addSensorErrors(drive, state.model, state.driveName);
  const entry = activeEntry();
  const cell = makeCell(entry, drive.capacityAh);
  let estimate;
  let sigma = null;
  if (state.gauge === 'count_charge') {
    estimate = countCharge(sensor.current, 1.0, cell, state.soc0);
  } else if (state.gauge === 'read_voltage') {
    estimate = readVoltage(sensor.current, sensor.voltage, cell);
  } else {
    const result = kalmanGauge(sensor.current, sensor.voltage, 1.0, cell, state.soc0, {
      sigmaCurrent: state.model.sensor.current_noise_A,
      sigmaVoltage: state.sigmaVoltage,
      sigmaWalk: SIGMA_WALK,
      sigmaSoc0: SIGMA_SOC0,
    });
    estimate = result.soc;
    sigma = result.sigma;
  }
  state.drive = drive;
  state.estimate = estimate;
  state.sigma = sigma;
  state.metrics = metricsAfter(estimate, sigma, drive.soc, AFTER_INDEX);
}

function renderStats() {
  const { rms, maxError, claimedWidth, coverage } = state.metrics;
  els.statRms.textContent = formatPoints(rms);
  els.statMax.textContent = formatPoints(maxError);
  if (claimedWidth === null) {
    els.statClaim.textContent = 'none';
    els.claimUnit.textContent = '';
    els.statCoverage.textContent = 'none';
    els.coverageUnit.textContent = '';
    els.outcome.textContent =
      `This gauge makes no range claim. After 30 minutes it is off by ` +
      `${formatPoints(rms)} points on average and by up to ${formatPoints(maxError)} points at worst.`;
    return;
  }
  els.statClaim.textContent = formatPoints(claimedWidth);
  els.claimUnit.textContent = 'points';
  els.statCoverage.textContent = formatShare(coverage);
  els.coverageUnit.textContent = '%';
  const rmsText = formatPoints(rms);
  const coverageText = formatShare(coverage);
  if (coverage >= 0.85) {
    els.outcome.textContent =
      `The claim holds: after 30 minutes the truth is inside the claimed range ` +
      `${coverageText}% of the time, and the gauge is off by ${rmsText} points on average.`;
  } else if (coverage >= 0.5) {
    els.outcome.textContent =
      `The claim partly holds: after 30 minutes the truth is inside the claimed range ` +
      `${coverageText}% of the time, and the gauge is off by ${rmsText} points on average.`;
  } else {
    els.outcome.textContent =
      `The claim fails: after 30 minutes the truth is inside the claimed range only ` +
      `${coverageText}% of the time, while the gauge is off by ${rmsText} points on average.`;
  }
}

function prepareCanvas(canvas) {
  const rect = canvas.getBoundingClientRect();
  const cssW = Math.max(240, rect.width || canvas.parentElement.clientWidth || 320);
  const cssH = Math.max(180, rect.height || 300);
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const targetW = Math.round(cssW * dpr);
  const targetH = Math.round(cssH * dpr);
  if (canvas.width !== targetW || canvas.height !== targetH) {
    canvas.width = targetW;
    canvas.height = targetH;
  }
  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, cssW, cssH);
  ctx.fillStyle = COLORS.card;
  ctx.fillRect(0, 0, cssW, cssH);
  ctx.font = '12px system-ui, -apple-system, "Segoe UI", sans-serif';
  ctx.textBaseline = 'middle';
  return { ctx, w: cssW, h: cssH };
}

function timeTicks(maxMinutes) {
  const candidates = [1, 2, 5, 10, 20, 30, 60, 120, 180, 300, 600];
  const raw = maxMinutes / 5;
  let step = candidates[candidates.length - 1];
  for (const value of candidates) {
    if (value >= raw) {
      step = value;
      break;
    }
  }
  const ticks = [];
  for (let value = 0; value <= maxMinutes + 1e-9; value += step) ticks.push(value);
  return ticks;
}

function drawChart() {
  if (!state.drive || !state.estimate) return;
  const { ctx, w, h } = prepareCanvas(els.chart);
  const truth = state.drive.soc;
  const estimate = state.estimate;
  const sigma = state.sigma;
  const n = truth.length;
  const duration = (n - 1) / 60;

  const padLeft = w < 420 ? 42 : 52;
  const padRight = 14;
  const padTop = 30;
  const padBottom = 42;
  const plotW = w - padLeft - padRight;
  const plotH = h - padTop - padBottom;
  const x = (minutes) => padLeft + (minutes / duration) * plotW;
  const y = (percent) => padTop + plotH * (1 - percent / 100);

  ctx.strokeStyle = COLORS.grid;
  ctx.fillStyle = COLORS.soft;
  ctx.lineWidth = 1;
  ctx.textAlign = 'right';
  for (let tick = 0; tick <= 100; tick += 20) {
    const ty = Math.round(y(tick)) + 0.5;
    ctx.beginPath();
    ctx.moveTo(padLeft, ty);
    ctx.lineTo(w - padRight, ty);
    ctx.stroke();
    ctx.fillText(String(tick), padLeft - 6, ty);
  }
  ctx.textAlign = 'center';
  for (const tick of timeTicks(duration)) {
    const tx = Math.round(x(tick)) + 0.5;
    ctx.beginPath();
    ctx.moveTo(tx, padTop);
    ctx.lineTo(tx, padTop + plotH);
    ctx.stroke();
    ctx.fillText(String(tick), tx, padTop + plotH + 14);
  }
  ctx.fillText('Time (min)', padLeft + plotW / 2, h - 10);
  ctx.textAlign = 'left';
  ctx.fillText('Charge level (%)', padLeft - 32, padTop - 18);

  const stride = Math.max(1, Math.floor(n / 1600));
  const indices = [];
  for (let i = 0; i < n; i += stride) indices.push(i);
  if (indices[indices.length - 1] !== n - 1) indices.push(n - 1);

  ctx.save();
  ctx.beginPath();
  ctx.rect(padLeft, padTop, plotW, plotH);
  ctx.clip();

  if (sigma) {
    ctx.beginPath();
    ctx.moveTo(x(indices[0] / 60), y((estimate[indices[0]] + 2 * sigma[indices[0]]) * 100));
    for (let k = 1; k < indices.length; k += 1) {
      const i = indices[k];
      ctx.lineTo(x(i / 60), y((estimate[i] + 2 * sigma[i]) * 100));
    }
    for (let k = indices.length - 1; k >= 0; k -= 1) {
      const i = indices[k];
      ctx.lineTo(x(i / 60), y((estimate[i] - 2 * sigma[i]) * 100));
    }
    ctx.closePath();
    ctx.fillStyle = COLORS.band;
    ctx.fill();
  }

  ctx.beginPath();
  ctx.moveTo(x(indices[0] / 60), y(truth[indices[0]] * 100));
  for (let k = 1; k < indices.length; k += 1) {
    const i = indices[k];
    ctx.lineTo(x(i / 60), y(truth[i] * 100));
  }
  ctx.strokeStyle = COLORS.ink;
  ctx.lineWidth = 2;
  ctx.lineJoin = 'round';
  ctx.lineCap = 'round';
  ctx.stroke();

  ctx.beginPath();
  ctx.moveTo(x(indices[0] / 60), y(estimate[indices[0]] * 100));
  for (let k = 1; k < indices.length; k += 1) {
    const i = indices[k];
    ctx.lineTo(x(i / 60), y(estimate[i] * 100));
  }
  ctx.strokeStyle = COLORS.gauge;
  ctx.lineWidth = 2.2;
  ctx.stroke();
  ctx.restore();

  const label = GAUGE_LABELS[state.gauge];
  const bandText = sigma ? ' with the claimed range shaded' : '';
  els.chart.setAttribute(
    'aria-label',
    `Charge level in percent against time in minutes: truth and ${label}${bandText}.`,
  );
  els.chartCaption.textContent =
    `${label} on ${state.driveName === 'HWGRADE1' ? 'highway with hills' : 'mixed driving'} ` +
    `at ${state.temperature.replace('C', ' °C')}, starting from ` +
    `${Math.round(state.soc0 * 100)} percent. Shaded band: claimed range, two standard ` +
    `deviations each side. Sensor errors use the study values and a fixed seed; the ` +
    `JavaScript noise draws differ from the NumPy draws in the Python study, so numbers ` +
    `differ slightly.`;
}

function render() {
  compute();
  renderStats();
  drawChart();
}

function applyPreset() {
  if (isKalman()) state.sigmaVoltage = presetSigma(state.gauge);
}

function bindControls() {
  for (const input of els.temperatureInputs) {
    input.addEventListener('change', () => {
      if (!input.checked) return;
      state.temperature = `${input.value}C`;
      updateControls();
      applyPreset();
      updateControls();
      render();
    });
  }
  for (const input of els.driveInputs) {
    input.addEventListener('change', () => {
      if (!input.checked) return;
      state.driveName = input.value;
      render();
    });
  }
  els.gauge.addEventListener('change', () => {
    state.gauge = els.gauge.value;
    applyPreset();
    updateControls();
    render();
  });
  els.toggleCautious.addEventListener('click', () => {
    state.gauge = state.gauge === 'cautious' ? 'textbook' : 'cautious';
    applyPreset();
    updateControls();
    render();
  });
  els.soc0.addEventListener('input', () => {
    state.soc0 = Number(els.soc0.value) / 100;
    els.soc0Value.textContent = `${els.soc0.value} %`;
    render();
  });
  els.knows.addEventListener('change', () => {
    state.knowsTemperature = els.knows.checked;
    applyPreset();
    updateControls();
    render();
  });
  els.trust.addEventListener('input', () => {
    state.sigmaVoltage = sigmaFromSlider(Number(els.trust.value));
    els.trustValue.textContent = formatSigma(state.sigmaVoltage);
    render();
  });
  window.addEventListener('resize', () => {
    cancelAnimationFrame(resizeRaf);
    resizeRaf = requestAnimationFrame(() => drawChart());
  });
}

function disableControls() {
  for (const element of document.querySelectorAll('input, select, button')) {
    element.disabled = true;
  }
}

async function init() {
  try {
    const [modelResponse, driveResponse] = await Promise.all([
      fetch(new URL('../model.json', import.meta.url)),
      fetch(new URL('../drives.bin', import.meta.url)),
    ]);
    if (!modelResponse.ok) throw new Error(`model.json: HTTP ${modelResponse.status}`);
    if (!driveResponse.ok) throw new Error(`drives.bin: HTTP ${driveResponse.status}`);
    state.model = await modelResponse.json();
    state.drives = decodeDrives(await driveResponse.arrayBuffer(), state.model);
  } catch (error) {
    els.loadError.hidden = false;
    els.loadError.textContent =
      `Could not load the drive data (${error.message}). Serve this folder over HTTP so ` +
      `the page can fetch model.json and drives.bin; opening index.html directly from ` +
      `disk usually blocks it.`;
    disableControls();
    return;
  }
  updateControls();
  bindControls();
  render();
}

init();
