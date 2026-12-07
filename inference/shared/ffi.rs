use crate::{text, username, vision::ImageDetector};
use anyhow::{ensure, Result};
use std::{
    ffi::{c_char, CStr, CString},
    panic::{catch_unwind, AssertUnwindSafe},
    path::Path,
    ptr,
};

unsafe fn string<'a>(p: *const c_char) -> Result<&'a str> {
    ensure!(!p.is_null(), "null string");
    Ok(unsafe { CStr::from_ptr(p) }.to_str()?)
}

fn response(call: impl FnOnce() -> Result<String>) -> *mut c_char {
    let result = catch_unwind(AssertUnwindSafe(call));
    let json = match result {
        Ok(Ok(value)) => value,
        Ok(Err(e)) => serde_json::json!({"error":format!("{e:#}")}).to_string(),
        Err(_) => r#"{"error":"inference panic"}"#.to_owned(),
    };
    CString::new(json).unwrap().into_raw()
}
#[no_mangle]
pub unsafe extern "C" fn ad_text(input: *const c_char) -> *mut c_char {
    response(|| {
        Ok(serde_json::to_string(
            &text::DEFAULT.predict(unsafe { string(input) }?)?,
        )?)
    })
}
#[no_mangle]
pub unsafe extern "C" fn ad_username(input: *const c_char) -> *mut c_char {
    response(|| {
        Ok(serde_json::to_string(&username::predict(unsafe {
            string(input)
        }?)?)?)
    })
}
#[no_mangle]
pub unsafe extern "C" fn ad_image_open(
    encoder: *const c_char,
    handle: *mut *mut ImageDetector,
) -> *mut c_char {
    response(|| {
        ensure!(!handle.is_null(), "null output handle");
        unsafe { *handle = ptr::null_mut() };
        let model = ImageDetector::open(Path::new(unsafe { string(encoder) }?))?;
        unsafe { *handle = Box::into_raw(Box::new(model)) };
        Ok("{}".into())
    })
}
#[no_mangle]
pub unsafe extern "C" fn ad_image_predict(
    handle: *const ImageDetector,
    path: *const c_char,
) -> *mut c_char {
    response(|| {
        ensure!(!handle.is_null(), "null image detector");
        Ok(serde_json::to_string(
            &unsafe { &*handle }.predict(Path::new(unsafe { string(path) }?))?,
        )?)
    })
}
#[no_mangle]
pub unsafe extern "C" fn ad_image_close(handle: *mut ImageDetector) {
    if !handle.is_null() {
        drop(unsafe { Box::from_raw(handle) });
    }
}
#[no_mangle]
pub unsafe extern "C" fn ad_string_free(value: *mut c_char) {
    if !value.is_null() {
        drop(unsafe { CString::from_raw(value) });
    }
}
