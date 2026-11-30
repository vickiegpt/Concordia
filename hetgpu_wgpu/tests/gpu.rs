//! Runs the benchmark PTX through the wgpu runtime and checks every kernel
//! against a CPU reference. Uses whatever adapter `WGPU_BACKEND` /
//! `WGPU_ADAPTER_NAME` select; skipped when the machine has no adapter.

use hetgpu_wgpu::{Runtime, DPTR_BASE};

fn runtime() -> Option<Runtime> {
    match Runtime::new(64 << 20) {
        Ok(r) => {
            eprintln!("adapter: {}", r.device_name());
            Some(r)
        }
        Err(e) => {
            eprintln!("skipping: {e}");
            None
        }
    }
}

fn f32s(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn read_f32(r: &mut Runtime, d: u64, n: usize) -> Vec<f32> {
    let mut b = vec![0u8; n * 4];
    r.download(d, &mut b).unwrap();
    b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
}

fn upload(r: &mut Runtime, v: &[f32]) -> u64 {
    let d = r.alloc(v.len() as u64 * 4).unwrap();
    r.upload(d, &f32s(v)).unwrap();
    d
}

fn close(a: &[f32], b: &[f32], tol: f32) {
    assert_eq!(a.len(), b.len());
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        assert!((x - y).abs() <= tol * (1.0 + y.abs()), "[{i}] {x} vs {y}");
    }
}

fn data(n: usize, seed: u32) -> Vec<f32> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            (s >> 8) as f32 / (1u32 << 24) as f32 - 0.5
        })
        .collect()
}

#[test]
fn bench_kernels_match_cpu() {
    let Some(mut r) = runtime() else { return };
    let m = r.load_module(include_str!("../../ptx_wgsl/tests/data/bench.ptx")).unwrap();
    let f = |r: &Runtime, n| r.get_function(m, n).unwrap();

    let n = 100_003usize;
    let (a, b) = (data(n, 1), data(n, 2));
    let (da, db, dc) = (upload(&mut r, &a), upload(&mut r, &b), r.alloc(n as u64 * 4).unwrap());
    let nn = n as i32;
    let vecadd = f(&r, "vecadd");
    r.launch(vecadd, [(n as u32).div_ceil(256), 1, 1], [256, 1, 1], 0, &[&da.to_le_bytes(), &db.to_le_bytes(), &dc.to_le_bytes(), &nn.to_le_bytes()]).unwrap();
    let want: Vec<f32> = a.iter().zip(&b).map(|(x, y)| x + y).collect();
    close(&read_f32(&mut r, dc, n), &want, 0.0);

    let saxpy = f(&r, "saxpy");
    r.launch(saxpy, [(n as u32).div_ceil(256), 1, 1], [256, 1, 1], 0, &[&nn.to_le_bytes(), &2.5f32.to_le_bytes(), &da.to_le_bytes(), &db.to_le_bytes()]).unwrap();
    let want: Vec<f32> = a.iter().zip(&b).map(|(x, y)| 2.5 * x + y).collect();
    close(&read_f32(&mut r, db, n), &want, 1e-6);

    let k = 96usize;
    let (ma, mb) = (data(k * k, 3), data(k * k, 4));
    let mut want = vec![0f32; k * k];
    for i in 0..k {
        for j in 0..k {
            want[i * k + j] = (0..k).map(|t| ma[i * k + t] * mb[t * k + j]).sum();
        }
    }
    let (dma, dmb, dmc) = (upload(&mut r, &ma), upload(&mut r, &mb), r.alloc((k * k) as u64 * 4).unwrap());
    let ki = k as i32;
    for name in ["matmul_naive", "matmul_tiled"] {
        r.memset(dmc, 0, (k * k) as u64 * 4).unwrap();
        let g = (k as u32).div_ceil(16);
        r.launch(f(&r, name), [g, g, 1], [16, 16, 1], 0, &[&dma.to_le_bytes(), &dmb.to_le_bytes(), &dmc.to_le_bytes(), &ki.to_le_bytes()]).unwrap();
        close(&read_f32(&mut r, dmc, k * k), &want, 1e-4);
    }

    let blocks = 64u32;
    let dp = r.alloc(blocks as u64 * 4).unwrap();
    r.launch(f(&r, "reduce_sum"), [blocks, 1, 1], [256, 1, 1], 0, &[&da.to_le_bytes(), &dp.to_le_bytes(), &nn.to_le_bytes()]).unwrap();
    let sum: f64 = read_f32(&mut r, dp, blocks as usize).iter().map(|&x| x as f64).sum();
    let want: f64 = a.iter().map(|&x| x as f64).sum();
    assert!((sum - want).abs() < 1e-2, "{sum} vs {want}");

    let bodies = 512usize;
    let pos: Vec<f32> = data(bodies * 4, 5).chunks(4).flat_map(|c| [c[0], c[1], c[2], c[3].abs() + 0.1]).collect();
    let (dpos, dacc) = (upload(&mut r, &pos), r.alloc(bodies as u64 * 16).unwrap());
    let eps2 = 0.01f32;
    r.launch(f(&r, "nbody"), [(bodies as u32).div_ceil(128), 1, 1], [128, 1, 1], 0, &[&dpos.to_le_bytes(), &dacc.to_le_bytes(), &(bodies as i32).to_le_bytes(), &eps2.to_le_bytes()]).unwrap();
    let got = read_f32(&mut r, dacc, bodies * 4);
    for i in 0..bodies {
        let mut acc = [0f32; 3];
        for j in 0..bodies {
            let d = [pos[j * 4] - pos[i * 4], pos[j * 4 + 1] - pos[i * 4 + 1], pos[j * 4 + 2] - pos[i * 4 + 2]];
            let d2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2] + eps2;
            let inv = 1.0 / d2.sqrt();
            let s = pos[j * 4 + 3] * inv * inv * inv;
            for c in 0..3 {
                acc[c] += d[c] * s;
            }
        }
        close(&got[i * 4..i * 4 + 3], &acc, 2e-3);
    }
}

#[test]
fn unaligned_copies_and_placement() {
    let Some(mut r) = runtime() else { return };
    let d = r.alloc(64).unwrap();
    assert!(d > DPTR_BASE && d % 256 == 0);
    r.upload(d + 3, b"hello, gpu").unwrap();
    let mut out = [0u8; 16];
    r.download(d, &mut out).unwrap();
    assert_eq!(&out, b"\0\0\0hello, gpu\0\0\0");
    let mut mid = [0u8; 5];
    r.download(d + 5, &mut mid).unwrap();
    assert_eq!(&mid, b"llo, ");
    r.memset(d + 1, 0x7f, 2).unwrap();
    r.download(d, &mut out[..4]).unwrap();
    assert_eq!(&out[..4], b"\0\x7f\x7fh");

    let at = DPTR_BASE + (1 << 20);
    r.alloc_at(at, 1000).unwrap();
    assert!(r.alloc_at(at + 256, 8).is_err());
    r.free(at).unwrap();
    r.alloc_at(at + 256, 8).unwrap();
    assert!(r.free(at).is_err());
}
