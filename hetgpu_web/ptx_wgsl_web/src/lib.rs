//! C ABI over `ptx_wgsl::translate` for JavaScript hosts:
//! `hg_alloc` a buffer, copy PTX into it, call `hg_translate`, then read
//! `hg_result_len` bytes of JSON at `hg_result_ptr`:
//! `{"ok":true,"kernels":[{name, params:[{name,offset,size}], param_bytes,
//! shared_bytes, dynamic_shared, uniform_bytes, warnings, template}]}` or
//! `{"ok":false,"error":"..."}`.

use std::cell::RefCell;
use std::fmt::Write as _;

thread_local! {
    static RESULT: RefCell<String> = RefCell::new(String::new());
}

fn quote(out: &mut String, s: &str) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

/// The JSON document described in the crate docs.
pub fn translate_json(ptx: &str) -> String {
    let mut out = String::new();
    match ptx_wgsl::translate(ptx) {
        Err(e) => {
            out.push_str("{\"ok\":false,\"error\":");
            quote(&mut out, &e.to_string());
            out.push('}');
        }
        Ok(m) => {
            out.push_str("{\"ok\":true,\"kernels\":[");
            for (i, k) in m.kernels.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                out.push_str("{\"name\":");
                quote(&mut out, &k.name);
                out.push_str(",\"params\":[");
                for (j, p) in k.params.iter().enumerate() {
                    if j > 0 {
                        out.push(',');
                    }
                    out.push_str("{\"name\":");
                    quote(&mut out, &p.name);
                    let _ = write!(out, ",\"offset\":{},\"size\":{}}}", p.offset, p.size);
                }
                let _ = write!(
                    out,
                    "],\"param_bytes\":{},\"shared_bytes\":{},\"dynamic_shared\":{},\"uniform_bytes\":{},\"warnings\":[",
                    k.param_bytes,
                    k.shared_bytes,
                    k.dynamic_shared,
                    k.uniform_bytes()
                );
                for (j, w) in k.warnings.iter().enumerate() {
                    if j > 0 {
                        out.push(',');
                    }
                    quote(&mut out, w);
                }
                out.push_str("],\"template\":");
                quote(&mut out, k.template());
                out.push('}');
            }
            out.push_str("]}");
        }
    }
    out
}

#[no_mangle]
pub extern "C" fn hg_alloc(len: usize) -> *mut u8 {
    let mut v = Vec::<u8>::with_capacity(len.max(1));
    let p = v.as_mut_ptr();
    std::mem::forget(v);
    p
}

/// # Safety
/// `p`/`len` must come from `hg_alloc`.
#[no_mangle]
pub unsafe extern "C" fn hg_free(p: *mut u8, len: usize) {
    drop(Vec::from_raw_parts(p, 0, len.max(1)));
}

/// # Safety
/// `p` must point at `len` readable bytes.
#[no_mangle]
pub unsafe extern "C" fn hg_translate(p: *const u8, len: usize) -> u32 {
    let json = match std::str::from_utf8(std::slice::from_raw_parts(p, len)) {
        Ok(ptx) => translate_json(ptx),
        Err(_) => "{\"ok\":false,\"error\":\"PTX is not UTF-8\"}".to_string(),
    };
    let ok = json.starts_with("{\"ok\":true");
    RESULT.with(|r| *r.borrow_mut() = json);
    ok as u32
}

#[no_mangle]
pub extern "C" fn hg_result_ptr() -> *const u8 {
    RESULT.with(|r| r.borrow().as_ptr())
}

#[no_mangle]
pub extern "C" fn hg_result_len() -> usize {
    RESULT.with(|r| r.borrow().len())
}
