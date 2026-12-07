use std::io::Cursor;
use tract_onnx::prelude::*;

pub(crate) fn load(bytes: &[u8]) -> TractResult<TypedRunnableModel<TypedModel>> {
    tract_onnx::onnx()
        .model_for_read(&mut Cursor::new(bytes))?
        .into_optimized()?
        .into_runnable()
}
