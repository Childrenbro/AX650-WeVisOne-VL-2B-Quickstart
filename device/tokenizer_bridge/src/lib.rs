//! Small C ABI around the same HF Tokenizers version as the validated Python service.
use std::ffi::{c_char, CStr, CString};
use std::panic::{catch_unwind, AssertUnwindSafe};
use tokenizers::Tokenizer;

#[no_mangle]
pub unsafe extern "C" fn hf_tokenizer_load(path: *const c_char) -> *mut Tokenizer {
    if path.is_null() { return std::ptr::null_mut(); }
    match catch_unwind(|| {
        let name = CStr::from_ptr(path).to_str().ok()?;
        Tokenizer::from_file(name).ok().map(|t| Box::into_raw(Box::new(t)))
    }) { Ok(Some(p)) => p, _ => std::ptr::null_mut() }
}

#[no_mangle]
pub unsafe extern "C" fn hf_tokenizer_encode(handle: *mut Tokenizer, text: *const c_char) -> *mut c_char {
    let result = catch_unwind(AssertUnwindSafe(|| -> Result<serde_json::Value, String> {
        if handle.is_null() || text.is_null() { return Err("Null tokenizer argument".into()); }
        let text = CStr::from_ptr(text).to_str().map_err(|e| e.to_string())?;
        let encoded = (*handle).encode(text, false).map_err(|e| e.to_string())?;
        let decoded = (*handle).decode(encoded.get_ids(), false).map_err(|e| e.to_string())?;
        Ok(serde_json::json!({"ids": encoded.get_ids(), "decoded": decoded}))
    }));
    let value = match result {
        Ok(Ok(v)) => v,
        Ok(Err(e)) => serde_json::json!({"error": e}),
        Err(_) => serde_json::json!({"error": "Tokenizer panicked"}),
    };
    CString::new(value.to_string()).unwrap().into_raw()
}

#[no_mangle]
pub unsafe extern "C" fn hf_tokenizer_string_free(text: *mut c_char) {
    if !text.is_null() { drop(CString::from_raw(text)); }
}

#[no_mangle]
pub unsafe extern "C" fn hf_tokenizer_destroy(handle: *mut Tokenizer) {
    if !handle.is_null() { drop(Box::from_raw(handle)); }
}
