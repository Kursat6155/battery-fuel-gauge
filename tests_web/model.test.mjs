import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';

import {
  addSensorErrors,
  countCharge,
  coverage,
  createRng,
  decodeDrives,
  kalmanGauge,
  makeCell,
  metricsAfter,
  normalNoise,
  readVoltage,
} from '../web/js/model.mjs';

const fixture = JSON.parse(
  readFileSync(new URL('./fixture.json', import.meta.url), 'utf8'),
);
const model = JSON.parse(readFileSync(new URL('../web/model.json', import.meta.url), 'utf8'));
const driveBytes = readFileSync(new URL('../web/drives.bin', import.meta.url));

function fixtureCell() {
  return makeCell(
    {
      r0: fixture.cell.r0,
      r1: fixture.cell.r1,
      r2: fixture.cell.r2,
      tau1: fixture.cell.tau1,
      tau2: fixture.cell.tau2,
      ocv_soc: fixture.cell.ocv_soc,
      ocv_voltage: fixture.cell.ocv_voltage,
    },
    fixture.cell.capacity_ah,
  );
}

function maxDifference(actual, expected) {
  assert.equal(actual.length, expected.length);
  let worst = 0;
  for (let i = 0; i < actual.length; i += 1) {
    const difference = Math.abs(actual[i] - expected[i]);
    if (difference > worst) worst = difference;
  }
  return worst;
}

test('JavaScript filter matches Python on the noise-free fixture to 1e-9', () => {
  const cell = fixtureCell();
  for (const name of ['textbook', 'cautious']) {
    const expected = fixture.expected[name];
    const result = kalmanGauge(
      fixture.drive.current,
      fixture.drive.voltage,
      1.0,
      cell,
      fixture.soc0,
      {
        sigmaCurrent: fixture.options.sigma_current,
        sigmaVoltage: expected.sigma_voltage,
        sigmaWalk: fixture.options.sigma_walk,
        sigmaSoc0: fixture.options.sigma_soc0,
      },
    );
    const socDiff = maxDifference(result.soc, expected.soc);
    const sigmaDiff = maxDifference(result.sigma, expected.sigma);
    assert.ok(socDiff < 1e-9, `${name} soc differs by ${socDiff}`);
    assert.ok(sigmaDiff < 1e-9, `${name} sigma differs by ${sigmaDiff}`);
  }
  assert.ok(
    maxDifference(
      countCharge(fixture.drive.current, 1.0, cell, fixture.soc0),
      fixture.count_charge,
    ) < 1e-12,
  );
  assert.ok(
    maxDifference(
      readVoltage(fixture.drive.current, fixture.drive.voltage, cell),
      fixture.read_voltage,
    ) < 1e-12,
  );
});

test('seeded noise repeats and coverage matches a hand count', () => {
  const a = normalNoise(10, 5, 0.05);
  const b = normalNoise(10, 5, 0.05);
  const c = normalNoise(10, 6, 0.05);
  assert.deepEqual(Array.from(a), Array.from(b));
  assert.notDeepEqual(Array.from(a), Array.from(c));
  assert.equal(typeof createRng(1)(), 'number');
  assert.equal(
    coverage([0, 0, 0, 0], [0.1, 0.1, 0.1, 0.1], [0.05, 0.15, 0.25, 0.3], 2),
    0.5,
  );
});

test('drives.bin decodes to the right lengths and ranges', () => {
  const expectedLengths = {
    '-10C': { HWGRADE1: 5187, REORDERED3: 15329 },
    '0C': { HWGRADE1: 6189, REORDERED3: 20771 },
    '25C': { HWGRADE1: 8389, REORDERED3: 32636 },
  };
  const drives = decodeDrives(driveBytes, model);
  let total = 0;
  for (const [temperature, names] of Object.entries(expectedLengths)) {
    const entry = model.temperatures[temperature];
    assert.ok(Math.abs(entry.effective_voltage_sigma) > 0);
    assert.ok(entry.ocv_soc.length >= 2);
    for (const [name, length] of Object.entries(names)) {
      const drive = drives[temperature][name];
      assert.equal(drive.length, length);
      assert.equal(drive.current.length, length);
      assert.equal(drive.voltage.length, length);
      assert.equal(drive.soc.length, length);
      assert.ok(drive.capacityAh > 0);
      total += length;
      let minCurrent = Infinity;
      let maxCurrent = -Infinity;
      let minVoltage = Infinity;
      let maxVoltage = -Infinity;
      let minSoc = Infinity;
      let maxSoc = -Infinity;
      for (let i = 0; i < length; i += 1) {
        const current = drive.current[i];
        const voltage = drive.voltage[i];
        const soc = drive.soc[i];
        assert.ok(Number.isFinite(current) && Number.isFinite(voltage) && Number.isFinite(soc));
        if (current < minCurrent) minCurrent = current;
        if (current > maxCurrent) maxCurrent = current;
        if (voltage < minVoltage) minVoltage = voltage;
        if (voltage > maxVoltage) maxVoltage = voltage;
        if (soc < minSoc) minSoc = soc;
        if (soc > maxSoc) maxSoc = soc;
      }
      assert.ok(minCurrent > -20 && maxCurrent < 20);
      assert.ok(minVoltage > 2.5 && maxVoltage < 4.5);
      assert.ok(minSoc >= 0 && maxSoc <= 1);
    }
  }
  assert.equal(driveBytes.length, total * 3 * 2);
  assert.equal(decodeDrives(driveBytes, model)['-10C'].HWGRADE1.length, 5187);
  assert.throws(() => decodeDrives(new ArrayBuffer(10), model), /too short|must be/);
});

test('default view is near the study -10 C HWGRADE1 textbook run', () => {
  const drives = decodeDrives(driveBytes, model);
  const drive = drives['-10C'].HWGRADE1;
  const sensor = addSensorErrors(drive, model, 'HWGRADE1');
  const entry = model.temperatures['-10C'];
  const cell = makeCell(entry, drive.capacityAh);
  const result = kalmanGauge(sensor.current, sensor.voltage, 1.0, cell, 0.7, {
    sigmaCurrent: model.sensor.current_noise_A,
    sigmaVoltage: 0.005,
    sigmaWalk: 0.01,
    sigmaSoc0: 0.3,
  });
  const metrics = metricsAfter(result.soc, result.sigma, drive.soc, 1800);
  // Study values for this run: rms 0.237506, coverage 0.006495.
  assert.ok(
    Math.abs(metrics.rms - 0.237506) < 0.015,
    `default rms ${metrics.rms} is not within 1.5 points of the study`,
  );
  assert.ok(
    Math.abs(metrics.coverage - 0.006495) < 0.015,
    `default coverage ${metrics.coverage} is not within 1.5 points of the study`,
  );
});
