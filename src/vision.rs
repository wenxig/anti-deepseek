use anyhow::{ensure, Context, Result};
use image::{imageops, ImageDecoder, ImageReader, Rgb, RgbImage};
use imageops::FilterType::CatmullRom;
use ndarray::{s, Array0, Array1, Array2};
use ndarray_npy::NpzReader;
use serde::Serialize;
use std::{io::Cursor, path::Path};
use tract_onnx::prelude::*;

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ImagePrediction {
    pub contains_character: bool,
    pub present: f64,
    pub absent: f64,
}

pub struct ImageDetector {
    encoder: TypedRunnableModel<TypedModel>,
    anchors: Array2<f32>,
    weight: Array1<f64>,
    bias: f64,
    slope: f64,
    offset: f64,
}

impl ImageDetector {
    pub fn open(path: &Path) -> Result<Self> {
        let onnx = tract_onnx::onnx();
        let mut proto = onnx
            .proto_model_for_path(path)
            .with_context(|| format!("读取视觉编码器 {}", path.display()))?;
        // Intermediate ONNX annotations repeat symbolic batch dimensions. Re-infer them for batch one.
        proto
            .graph
            .as_mut()
            .context("missing ONNX graph")?
            .value_info
            .clear();
        let mut graph = onnx
            .model_for_proto_model(&proto)?
            .with_input_fact(0, f32::fact([1, 3, 224, 224]).into())?;
        let output = *graph
            .output_outlets()?
            .iter()
            .find(|&&o| graph.outlet_label(o) == Some("image_embeds"))
            .context("missing image_embeds output")?;
        graph.set_output_outlets(&[output])?;
        let encoder = graph.into_optimized()?.into_runnable()?;
        let mut model =
            NpzReader::new(Cursor::new(include_bytes!("../model/image/classifier.npz")))?;
        let anchors: Array2<f32> = model.by_name("anchors")?;
        let weight: Array1<f64> = model.by_name("weight")?;
        ensure!(
            anchors.ncols() == 512 && weight.len() == 512 + anchors.nrows(),
            "unexpected classifier dimensions"
        );
        let mut scalar = |name| -> Result<f64> {
            let value: Array0<f64> = model.by_name(name)?;
            Ok(value.into_scalar())
        };
        Ok(Self {
            encoder,
            anchors,
            weight,
            bias: scalar("bias")?,
            slope: scalar("slope")?,
            offset: scalar("offset")?,
        })
    }

    fn score(&self, view: &RgbImage) -> Result<f64> {
        let pixels = tract_ndarray::Array4::from_shape_fn((1, 3, 224, 224), |(_, c, y, x)| {
            (view.get_pixel(x as u32, y as u32)[c] as f32 / 255.0
                - [0.48145466, 0.4578275, 0.40821073][c])
                / [0.26862954, 0.2613026, 0.2757771][c]
        });
        let outputs = self.encoder.run(tvec!(pixels.into_tensor().into()))?;
        let values = outputs[0].as_slice::<f32>()?;
        ensure!(values.len() == 512, "unexpected embedding length");
        let mut vector = Array1::from_vec(values.to_vec());
        let norm = vector.dot(&vector).sqrt();
        ensure!(norm.is_finite() && norm > 0.0, "invalid embedding");
        vector /= norm;
        let similarities = self.anchors.dot(&vector);
        Ok(self.bias
            + self.weight.slice(s![..512]).dot(&vector.mapv(f64::from))
            + self
                .weight
                .slice(s![512..])
                .dot(&similarities.mapv(|v| f64::from(4.0 * v))))
    }

    pub fn predict(&self, path: &Path) -> Result<ImagePrediction> {
        let mut decoder = ImageReader::open(path)?
            .with_guessed_format()?
            .into_decoder()?;
        let orientation = decoder.orientation()?;
        let mut image = image::DynamicImage::from_decoder(decoder)?;
        image.apply_orientation(orientation);
        // Composite on white before resizing to avoid colour bleed from transparent pixels.
        let rgba = image.into_rgba8();
        let rgb = RgbImage::from_fn(rgba.width(), rgba.height(), |x, y| {
            let p = rgba.get_pixel(x, y);
            let a = u32::from(p[3]);
            Rgb(std::array::from_fn(|c| {
                ((u32::from(p[c]) * a + 255 * (255 - a) + 127) / 255) as u8
            }))
        });
        let whole = imageops::resize(&rgb, 224, 224, CatmullRom);
        let mut best = self.score(&whole)?;
        for y in [0, 88] {
            for x in [0, 88] {
                let tile = imageops::crop_imm(&whole, x, y, 136, 136).to_image();
                best = best.max(self.score(&imageops::resize(&tile, 224, 224, CatmullRom))?);
            }
        }
        let present = 1.0 / (1.0 + (-(best * self.slope + self.offset).clamp(-60.0, 60.0)).exp());
        Ok(ImagePrediction {
            contains_character: present >= 0.5,
            present,
            absent: 1.0 - present,
        })
    }
}
