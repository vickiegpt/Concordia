// Runs the benchmark PTX through hetgpu.js and checks every kernel against a
// CPU reference (the browser twin of hetgpu_wgpu/tests/gpu.rs).
import { DPTR_BASE } from '../hetgpu.js';

const f32b = (a) => new Uint8Array(new Float32Array(a).buffer);
const i32b = (v) => new Uint8Array(new Int32Array([v]).buffer);
const u64b = (v) => new Uint8Array(new BigUint64Array([BigInt(v)]).buffer);
const asF32 = (u8) => new Float32Array(u8.buffer, u8.byteOffset, u8.length / 4);

function data(n, seed) {
  const out = new Float32Array(n);
  let s = seed >>> 0;
  for (let i = 0; i < n; i++) {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    out[i] = (s >>> 8) / (1 << 24) - 0.5;
  }
  return out;
}

function close(name, got, want, tol) {
  for (let i = 0; i < want.length; i++) {
    if (!(Math.abs(got[i] - want[i]) <= tol * (1 + Math.abs(want[i])))) {
      throw new Error(`${name}[${i}] ${got[i]} vs ${want[i]}`);
    }
  }
}

export async function selftest(gpu, ptx, log = () => {}) {
  const checks = [];
  const pass = (name) => {
    checks.push(name);
    log(`ok ${name}`);
  };
  const up = async (arr) => {
    const d = gpu.alloc(arr.length * 4);
    await gpu.upload(d, f32b(arr));
    return d;
  };
  const read = async (d, n) => asF32(await gpu.download(d, n * 4));
  const m = gpu.loadModule(ptx);
  const fn = (name) => gpu.getFunction(m, name);

  const n = 100003;
  const a = data(n, 1);
  const b = data(n, 2);
  const da = await up(a);
  const db = await up(b);
  const dc = gpu.alloc(n * 4);
  await gpu.launch(fn('vecadd'), [Math.ceil(n / 256), 1, 1], [256, 1, 1], 0, [u64b(da), u64b(db), u64b(dc), i32b(n)]);
  close('vecadd', await read(dc, n), a.map((x, i) => Math.fround(x + b[i])), 0);
  pass('vecadd');

  await gpu.launch(fn('saxpy'), [Math.ceil(n / 256), 1, 1], [256, 1, 1], 0, [i32b(n), f32b([2.5]), u64b(da), u64b(db)]);
  close('saxpy', await read(db, n), a.map((x, i) => Math.fround(2.5 * x + b[i])), 1e-6);
  pass('saxpy');

  const k = 96;
  const ma = data(k * k, 3);
  const mb = data(k * k, 4);
  const want = new Float32Array(k * k);
  for (let i = 0; i < k; i++) {
    for (let j = 0; j < k; j++) {
      let s = 0;
      for (let t = 0; t < k; t++) s = Math.fround(s + Math.fround(ma[i * k + t] * mb[t * k + j]));
      want[i * k + j] = s;
    }
  }
  const dma = await up(ma);
  const dmb = await up(mb);
  const dmc = gpu.alloc(k * k * 4);
  for (const name of ['matmul_naive', 'matmul_tiled']) {
    await gpu.memset(dmc, 0, k * k * 4);
    const g = Math.ceil(k / 16);
    await gpu.launch(fn(name), [g, g, 1], [16, 16, 1], 0, [u64b(dma), u64b(dmb), u64b(dmc), i32b(k)]);
    close(name, await read(dmc, k * k), want, 1e-4);
    pass(name);
  }

  const blocks = 64;
  const dp = gpu.alloc(blocks * 4);
  await gpu.launch(fn('reduce_sum'), [blocks, 1, 1], [256, 1, 1], 0, [u64b(da), u64b(dp), i32b(n)]);
  const sum = (await read(dp, blocks)).reduce((s, x) => s + x, 0);
  const wsum = a.reduce((s, x) => s + x, 0);
  if (!(Math.abs(sum - wsum) < 1e-2)) throw new Error(`reduce_sum ${sum} vs ${wsum}`);
  pass('reduce_sum');

  const bodies = 512;
  const raw = data(bodies * 4, 5);
  const pos = new Float32Array(bodies * 4);
  for (let i = 0; i < bodies; i++) {
    pos.set([raw[i * 4], raw[i * 4 + 1], raw[i * 4 + 2], Math.abs(raw[i * 4 + 3]) + 0.1], i * 4);
  }
  const dpos = await up(pos);
  const dacc = gpu.alloc(bodies * 16);
  const eps2 = 0.01;
  await gpu.launch(fn('nbody'), [Math.ceil(bodies / 128), 1, 1], [128, 1, 1], 0, [u64b(dpos), u64b(dacc), i32b(bodies), f32b([eps2])]);
  const got = await read(dacc, bodies * 4);
  for (let i = 0; i < bodies; i++) {
    const acc = [0, 0, 0];
    for (let j = 0; j < bodies; j++) {
      const d = [0, 1, 2].map((c) => pos[j * 4 + c] - pos[i * 4 + c]);
      const d2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2] + eps2;
      const inv = 1 / Math.sqrt(d2);
      const s = pos[j * 4 + 3] * inv * inv * inv;
      for (let c = 0; c < 3; c++) acc[c] += d[c] * s;
    }
    close(`nbody[${i}]`, got.subarray(i * 4, i * 4 + 3), acc, 2e-3);
  }
  pass('nbody');

  const d = gpu.alloc(64);
  if (!(d > DPTR_BASE && d % 256n === 0n)) throw new Error(`bad pointer ${d}`);
  await gpu.upload(d + 3n, new TextEncoder().encode('hello, gpu'));
  const s16 = await gpu.download(d, 16);
  if (String.fromCharCode(...s16) !== '\0\0\0hello, gpu\0\0\0') throw new Error('unaligned upload');
  if (String.fromCharCode(...(await gpu.download(d + 5n, 5))) !== 'llo, ') throw new Error('unaligned download');
  await gpu.memset(d + 1n, 0x7f, 2);
  if (String.fromCharCode(...(await gpu.download(d, 4))) !== '\0\x7f\x7fh') throw new Error('unaligned memset');
  const at = DPTR_BASE + (32n << 20n);
  gpu.allocAt(at, 1000);
  let threw = false;
  try {
    gpu.allocAt(at + 256n, 8);
  } catch {
    threw = true;
  }
  if (!threw) throw new Error('overlapping allocAt accepted');
  gpu.free(at);
  gpu.allocAt(at + 256n, 8);
  pass('unaligned+placement');
  await gpu.synchronize();
  return { device: gpu.deviceName, launches: gpu.launches, checks };
}
