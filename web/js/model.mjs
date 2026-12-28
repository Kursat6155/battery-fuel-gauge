// Pure data model for the battery fuel-gauge browser page.
// No DOM access here: every function can be tested in Node.

const BYTES_PER_VALUE = 2;
const VALUES_PER_SAMPLE = 3;
const BYTES_PER_SAMPLE = BYTES_PER_VALUE * VALUES_PER_SAMPLE;

function asBytes(source) {
  if (source instanceof ArrayBuffer) return new Uint8Array(source);
  if (ArrayBuffer.isView(source)) {
    return new Uint8Array(source.buffer, source.byteOffset, source.byteLength);
  }
  throw new TypeError('Expected an ArrayBuffer or a typed array');
}

/** Decode web/drives.bin using the layout stored in web/model.json. */
export function decodeDrives(source, model) {
  const bytes = asBytes(source);
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const encoding = model.encoding || {};
  const voltageScale = Number(encoding.voltage_units_per_volt);
  if (!Number.isFinite(voltageScale) || voltageScale <= 0) {
    throw new Error('model.json is missing encoding.voltage_units_per_volt');
  }
  const out = {};
  let expectedBytes = 0;
  for (const temperature of Object.keys(model.temperatures)) {
    const entry = model.temperatures[temperature];
    out[temperature] = {};
    for (const name of Object.keys(entry.drives)) {
      const meta = entry.drives[name];
      const length = Number(meta.length);
      const offset = Number(meta.offset);
      const capacityAh = Number(meta.capacity_ah);
      if (!Number.isInteger(length) || length < 1 || !Number.isInteger(offset) || offset < 0) {
        throw new Error(`Invalid drive metadata for ${temperature} ${name}`);
      }
      const start = offset * BYTES_PER_SAMPLE;
      const end = start + length * BYTES_PER_SAMPLE;
      if (end > bytes.byteLength) {
        throw new Error(`drives.bin is too short for ${temperature} ${name}`);
      }
      expectedBytes = Math.max(expectedBytes, end);
      const current = new Float64Array(length);
      const voltage = new Float64Array(length);
      const soc = new Float64Array(length);
      for (let i = 0; i < length; i += 1) {
        const pos = start + i * BYTES_PER_SAMPLE;
        current[i] = view.getInt16(pos, true) / 1000;
        voltage[i] = view.getUint16(pos + 2, true) / voltageScale;
        soc[i] = view.getUint16(pos + 4, true) / 10000;
      }
      out[temperature][name] = {
        name,
        temperature,
        length,
        capacityAh,
        current,
        voltage,
        soc,
      };
    }
  }
  if (bytes.byteLength !== expectedBytes) {
    throw new Error(
      `drives.bin must be ${expectedBytes} bytes, got ${bytes.byteLength} bytes`,
    );
  }
  return out;
}

/** Build the cell object expected by the filters from one temperature model. */
export function makeCell(modelEntry, capacityAh) {
  return {
    capacityAh,
    r0: modelEntry.r0,
    r1: modelEntry.r1,
    r2: modelEntry.r2,
    tau1: modelEntry.tau1,
    tau2: modelEntry.tau2,
    ocvSoc: modelEntry.ocv_soc,
    ocvVoltage: modelEntry.ocv_voltage,
  };
}

function bisectRight(values, target) {
  let lo = 0;
  let hi = values.length;
  while (lo < hi) {
    const mid = (lo + hi) >>> 1;
    if (target < values[mid]) hi = mid;
    else lo = mid + 1;
  }
  return lo;
}

function lowerBound(values, target) {
  let lo = 0;
  let hi = values.length;
  while (lo < hi) {
    const mid = (lo + hi) >>> 1;
    if (values[mid] < target) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

/** Port of fuelgauge.gauges.kalman_gauge_fast for a constant time step. */
export function kalmanGauge(current, voltage, dt, cell, soc0, options = {}) {
  const sigmaCurrent = options.sigmaCurrent ?? 0.05;
  const sigmaVoltage = options.sigmaVoltage ?? 0.02;
  const sigmaWalk = options.sigmaWalk ?? 0.002;
  const sigmaSoc0 = options.sigmaSoc0 ?? 0.05;
  if (!(sigmaCurrent >= 0) || !Number.isFinite(sigmaCurrent)) {
    throw new RangeError('sigmaCurrent must be non-negative and finite');
  }
  if (!(sigmaVoltage > 0) || !Number.isFinite(sigmaVoltage)) {
    throw new RangeError('sigmaVoltage must be positive and finite');
  }
  if (!(sigmaWalk >= 0) || !Number.isFinite(sigmaWalk)) {
    throw new RangeError('sigmaWalk must be non-negative and finite');
  }
  if (!(sigmaSoc0 >= 0) || !Number.isFinite(sigmaSoc0)) {
    throw new RangeError('sigmaSoc0 must be non-negative and finite');
  }
  if (!(dt >= 0) || !Number.isFinite(dt)) {
    throw new RangeError('dt must be non-negative and finite');
  }

  const n = current.length;
  if (voltage.length !== n) throw new Error('current and voltage must have the same length');
  const socOut = new Float64Array(n);
  const sigmaOut = new Float64Array(n);
  const innovation = new Float64Array(n);
  const innovationStd = new Float64Array(n);

  const socList = cell.ocvSoc;
  const voltList = cell.ocvVoltage;
  const nSegment = socList.length - 1;

  const rMeas = sigmaVoltage ** 2;
  const qCurrent = sigmaCurrent ** 2;
  const qWalk = sigmaWalk ** 2;
  const cap = cell.capacityAh;
  const { r0, r1, r2, tau1, tau2 } = cell;

  const a1 = Math.exp(-dt / tau1);
  const a2 = Math.exp(-dt / tau2);
  const b0 = dt / (3600 * cap);
  const b1 = r1 * (1 - a1);
  const b2 = r2 * (1 - a2);
  const q00Walk = qWalk * dt / 3600;
  const qb00 = qCurrent * b0 * b0 + q00Walk;
  const qb01 = qCurrent * b0 * b1;
  const qb02 = qCurrent * b0 * b2;
  const qb11 = qCurrent * b1 * b1;
  const qb12 = qCurrent * b1 * b2;
  const qb22 = qCurrent * b2 * b2;

  let x0 = soc0;
  let x1 = 0;
  let x2 = 0;
  let p00 = sigmaSoc0 ** 2;
  let p01 = 0;
  let p02 = 0;
  let p11 = 0;
  let p12 = 0;
  let p22 = 0;

  for (let k = 0; k < n; k += 1) {
    const cur = current[k];
    const xp0 = x0 + b0 * cur;
    const xp1 = a1 * x1 + b1 * cur;
    const xp2 = a2 * x2 + b2 * cur;

    const pp00 = p00 + qb00;
    const pp01 = a1 * p01 + qb01;
    const pp02 = a2 * p02 + qb02;
    const pp11 = a1 * a1 * p11 + qb11;
    const pp12 = a1 * a2 * p12 + qb12;
    const pp22 = a2 * a2 * p22 + qb22;

    const inside = xp0 < 0 ? 0 : xp0 > 1 ? 1 : xp0;
    let slopeIndex = bisectRight(socList, inside) - 1;
    if (slopeIndex < 0) slopeIndex = 0;
    else if (slopeIndex > nSegment - 1) slopeIndex = nSegment - 1;
    const slope =
      (voltList[slopeIndex + 1] - voltList[slopeIndex]) /
      (socList[slopeIndex + 1] - socList[slopeIndex]);
    let ocvInside;
    if (inside <= socList[0]) {
      ocvInside = voltList[0];
    } else if (inside >= socList[socList.length - 1]) {
      ocvInside = voltList[voltList.length - 1];
    } else {
      const idx = bisectRight(socList, inside) - 1;
      const segSlope =
        (voltList[idx + 1] - voltList[idx]) / (socList[idx + 1] - socList[idx]);
      ocvInside = voltList[idx] + segSlope * (inside - socList[idx]);
    }
    const h0 = slope;
    const ocvPred = ocvInside + slope * (xp0 - inside);
    const vPred = ocvPred + r0 * cur + xp1 + xp2;
    const innov = voltage[k] - vPred;

    const sValue =
      pp00 * h0 * h0 +
      pp11 +
      pp22 +
      2 * h0 * (pp01 + pp02) +
      2 * pp12 +
      rMeas;
    const k0 = (pp00 * h0 + pp01 + pp02) / sValue;
    const k1 = (pp01 * h0 + pp11 + pp12) / sValue;
    const k2 = (pp02 * h0 + pp12 + pp22) / sValue;

    x0 = xp0 + k0 * innov;
    x1 = xp1 + k1 * innov;
    x2 = xp2 + k2 * innov;

    p00 = pp00 - sValue * k0 * k0;
    p01 = pp01 - sValue * k0 * k1;
    p02 = pp02 - sValue * k0 * k2;
    p11 = pp11 - sValue * k1 * k1;
    p12 = pp12 - sValue * k1 * k2;
    p22 = pp22 - sValue * k2 * k2;

    socOut[k] = x0;
    sigmaOut[k] = Math.sqrt(Math.max(p00, 0));
    innovation[k] = innov;
    innovationStd[k] = Math.sqrt(sValue);
  }

  return { soc: socOut, sigma: sigmaOut, innovation, innovationStd };
}

/** Integrate measured current from soc0 and clip each estimate to [0, 1]. */
export function countCharge(current, dt, cell, soc0) {
  const n = current.length;
  const out = new Float64Array(n);
  const factor = dt / (3600 * cell.capacityAh);
  let level = soc0;
  for (let k = 0; k < n; k += 1) {
    level += current[k] * factor;
    out[k] = level < 0 ? 0 : level > 1 ? 1 : level;
  }
  return out;
}

function invertOcv(ocvSoc, ocvVoltage, voltage) {
  const last = ocvVoltage.length - 1;
  if (voltage < ocvVoltage[0]) return ocvSoc[0];
  if (voltage > ocvVoltage[last]) return ocvSoc[last];
  const lo = lowerBound(ocvVoltage, voltage);
  const hi = bisectRight(ocvVoltage, voltage);
  if (lo < hi && ocvVoltage[lo] === voltage) {
    return 0.5 * (ocvSoc[lo] + ocvSoc[hi - 1]);
  }
  const i = lo - 1;
  const slope =
    (ocvSoc[i + 1] - ocvSoc[i]) / (ocvVoltage[i + 1] - ocvVoltage[i]);
  return ocvSoc[i] + slope * (voltage - ocvVoltage[i]);
}

/** Read charge level from voltage after removing the ohmic drop. */
export function readVoltage(current, voltage, cell) {
  const n = current.length;
  const out = new Float64Array(n);
  for (let k = 0; k < n; k += 1) {
    out[k] = invertOcv(cell.ocvSoc, cell.ocvVoltage, voltage[k] - cell.r0 * current[k]);
  }
  return out;
}

/** Share of samples with |estimate - truth| <= k * sigma. */
export function coverage(estimate, sigma, truth, k = 2) {
  if (!estimate.length || estimate.length !== sigma.length || estimate.length !== truth.length) {
    throw new Error('estimate, sigma and truth must have the same non-zero length');
  }
  let inside = 0;
  for (let i = 0; i < estimate.length; i += 1) {
    if (Math.abs(estimate[i] - truth[i]) <= k * sigma[i]) inside += 1;
  }
  return inside / estimate.length;
}

/** Deterministic 32-bit generator (mulberry32), returning floats in [0, 1). */
export function createRng(seed = 20261228) {
  let a = seed >>> 0;
  return function next() {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function fillNormal(rng, out, sigma) {
  for (let i = 0; i < out.length; i += 2) {
    const u1 = Math.max(rng(), Number.EPSILON);
    const u2 = rng();
    const radius = Math.sqrt(-2 * Math.log(u1));
    const angle = 2 * Math.PI * u2;
    out[i] = sigma * radius * Math.cos(angle);
    if (i + 1 < out.length) out[i + 1] = sigma * radius * Math.sin(angle);
  }
  return out;
}

/** Gaussian noise with mean 0 and standard deviation sigma from a fixed seed. */
export function normalNoise(count, seed, sigma = 1) {
  return fillNormal(createRng(seed), new Float64Array(count), sigma);
}

/**
 * Add the study's sensor errors to one decoded drive.
 * Current gets a +offset and both channels get Gaussian noise from one fixed seed.
 * The JavaScript generator is not NumPy's, so the noise draws differ.
 */
export function addSensorErrors(drive, model, driveName) {
  const sensor = model.sensor;
  const index = sensor.test_drives.indexOf(driveName);
  if (index < 0) throw new Error(`Unknown test drive ${driveName}`);
  const seed = sensor.seed_base + index;
  const n = drive.length;
  const rng = createRng(seed);
  const currentNoise = fillNormal(rng, new Float64Array(n), sensor.current_noise_A);
  const voltageNoise = fillNormal(rng, new Float64Array(n), sensor.voltage_noise_V);
  const current = new Float64Array(n);
  const voltage = new Float64Array(n);
  for (let i = 0; i < n; i += 1) {
    current[i] = drive.current[i] + sensor.current_offset_A + currentNoise[i];
    voltage[i] = drive.voltage[i] + voltageNoise[i];
  }
  return { current, voltage };
}

export function median(values) {
  if (!values.length) throw new Error('Cannot take the median of no values');
  const sorted = Float64Array.from(values).sort();
  const mid = sorted.length >> 1;
  if (sorted.length % 2 === 1) return sorted[mid];
  return 0.5 * (sorted[mid - 1] + sorted[mid]);
}

/**
 * Metrics from sample afterIndex to the end. Charge fractions are returned as
 * fractions (multiply by 100 for percentage points). Pass sigma = null when the
 * gauge makes no claim.
 */
export function metricsAfter(estimate, sigma, truth, afterIndex = 1800) {
  const n = estimate.length;
  if (n !== truth.length || (sigma !== null && sigma.length !== n)) {
    throw new Error('estimate, truth and sigma must have the same length');
  }
  if (afterIndex < 0 || afterIndex >= n) throw new RangeError('afterIndex is outside the drive');
  let sumSquares = 0;
  let maxError = 0;
  let count = 0;
  for (let i = afterIndex; i < n; i += 1) {
    const error = estimate[i] - truth[i];
    sumSquares += error * error;
    const absolute = Math.abs(error);
    if (absolute > maxError) maxError = absolute;
    count += 1;
  }
  if (sigma === null) {
    return {
      rms: Math.sqrt(sumSquares / count),
      maxError,
      claimedWidth: null,
      coverage: null,
    };
  }
  const widths = new Float64Array(count);
  let inside = 0;
  let index = 0;
  for (let i = afterIndex; i < n; i += 1) {
    const width = 2 * sigma[i];
    widths[index] = width;
    index += 1;
    if (Math.abs(estimate[i] - truth[i]) <= width) inside += 1;
  }
  return {
    rms: Math.sqrt(sumSquares / count),
    maxError,
    claimedWidth: median(widths),
    coverage: inside / count,
  };
}
