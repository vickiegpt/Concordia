//! Every translated kernel must be valid WGSL according to naga, which is
//! the front end both wgpu-native (Vulkan/Metal/DX12) and Firefox use.

fn validate(name: &str, wgsl: &str) {
    let module = naga::front::wgsl::parse_str(wgsl)
        .unwrap_or_else(|e| panic!("{name}: parse: {}\n{wgsl}", e.emit_to_string(wgsl)));
    naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::empty())
        .validate(&module)
        .unwrap_or_else(|e| panic!("{name}: validate: {}\n{wgsl}", e.emit_to_string(wgsl)));
}

pub fn checked_simd(ty: &str, op: &str, sm: u32) -> String {
    format!(
        r#"// mvvm-checked-simd-v1; tenant=test
.version 8.7
.target sm_{sm}
.address_size 64
.visible .entry mvvm_simd(
    .param .u64 input,
    .param .u64 output,
    .param .u32 count
)
{{
    .reg .pred p;
    .reg .u32 lane, block;
    .reg .u64 src, dst, offset;
    .reg .{ty} a, b, c;
    mov.u32 block, %ctaid.x;
    setp.ne.u32 p, block, 0;
    @p bra done;
    mov.u32 lane, %tid.x;
    setp.ge.u32 p, lane, 4;
    @p bra done;
    ld.param.u64 src, [input];
    ld.param.u64 dst, [output];
    mul.wide.u32 offset, lane, 4;
    add.u64 src, src, offset;
    add.u64 dst, dst, offset;
    ld.global.{ty} a, [src];
    ld.global.{ty} b, [src+16];
    {op} c, a, b;
    st.global.{ty} [dst], c;
done:
    ret;
}}
"#
    )
}

#[test]
fn bench_kernels_are_valid_wgsl() {
    let ptx = include_str!("data/bench.ptx");
    let module = ptx_wgsl::translate(ptx).expect("translate bench.ptx");
    let names: Vec<_> = module.kernels.iter().map(|k| k.name.as_str()).collect();
    assert_eq!(names.len(), 6, "{names:?}");
    for k in &module.kernels {
        validate(&k.name, &k.wgsl([256, 1, 1], 0));
        validate(&k.name, &k.wgsl([16, 16, 1], 4096));
    }
}

#[test]
fn mvvm_checked_simd_is_valid_wgsl() {
    for (ty, op) in [
        ("f32", "add.rn.f32"),
        ("f32", "sub.rn.f32"),
        ("f32", "mul.rn.f32"),
        ("u32", "add.u32"),
        ("u32", "sub.u32"),
        ("u32", "mul.lo.u32"),
    ] {
        let ptx = checked_simd(ty, op, 120);
        let module = ptx_wgsl::translate(&ptx).unwrap_or_else(|e| panic!("{op}: {e}"));
        let k = module.kernel("mvvm_simd").expect("mvvm_simd");
        assert_eq!(k.param_bytes, 20);
        validate(op, &k.wgsl([4, 1, 1], 0));
    }
}
