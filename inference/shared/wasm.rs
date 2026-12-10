use crate::{text, username};
use wasm_bindgen::prelude::*;

#[wasm_bindgen]
pub fn predict_text(input: &str) -> Result<String, JsError> {
    let prediction = text::DEFAULT
        .predict(input)
        .map_err(|error| JsError::new(&format!("{error:#}")))?;
    serde_json::to_string(&prediction).map_err(|error| JsError::new(&error.to_string()))
}

#[wasm_bindgen]
pub fn predict_username(input: &str) -> Result<String, JsError> {
    let prediction = username::predict(input)
        .map_err(|error| JsError::new(&format!("{error:#}")))?;
    serde_json::to_string(&prediction).map_err(|error| JsError::new(&error.to_string()))
}
