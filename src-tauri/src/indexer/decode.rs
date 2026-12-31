use super::resize;
use crate::config::{HALF_DIM_SCALING, QUATER_DIM_SCALING};
use crate::models::model::ModelSpec;
use crate::time_block;
use exif::{In, Reader, Tag};
use image::metadata::Orientation;
use image::{DynamicImage, ImageDecoder, ImageReader, RgbImage, load_from_memory};
use std::borrow::Cow;
use std::io::Cursor;
use std::path::Path;
use turbojpeg::{Decompressor, Image, PixelFormat, ScalingFactor};

pub type LoadedImage = (Vec<f32>, Vec<u8>, f32, Option<Vec<u8>>);

pub fn load_image(path: &Path, thumbnail_size: u32, spec: ModelSpec) -> Option<LoadedImage> {
    match load_image_inner(path, thumbnail_size, spec) {
        Some(v) => Some(v),
        None => {
            eprintln!(
                "[skip] {} - check error messages above for details",
                file_name(path)
            );
            None
        }
    }
}

fn load_image_inner(path: &Path, thumbnail_size: u32, spec: ModelSpec) -> Option<LoadedImage> {
    let name = file_name(path);
    let rgb = decode_file(path, &name)?;

    let (w, h) = rgb.dimensions();
    let aspect_ratio = w as f32 / h as f32;

    resize::resize_and_embed(rgb, w, h, thumbnail_size, &name, spec)
        .map(|(chw, thumb)| (chw, thumb, aspect_ratio, None))
}

pub fn load_image_for_embedding(path: &Path, spec: ModelSpec) -> Option<Vec<f32>> {
    let name = file_name(path);
    let rgb = decode_file(path, &name)?;

    let (w, h) = rgb.dimensions();
    resize::resize_for_embedding_only(rgb, w, h, &name, spec)
}

/// Reads a file and decodes it, choosing the JPEG path by its magic bytes.
fn decode_file(path: &Path, filename: &str) -> Option<RgbImage> {
    let data = std::fs::read(path).ok()?;

    if data.starts_with(&[0xFF, 0xD8]) {
        decode_jpeg(&data, filename)
    } else {
        decode_other(&data, filename)
    }
}

fn file_name(path: &Path) -> Cow<'_, str> {
    path.file_name()
        .map(|n| n.to_string_lossy())
        .unwrap_or(Cow::Borrowed("unknown"))
}

fn decode_jpeg(data: &[u8], filename: &str) -> Option<RgbImage> {
    time_block!("decode JPEG (turbojpeg)", {
        let orientation = read_exif_orientation(data);

        match decode_turbojpeg(data) {
            Some(decoded) => {
                let mut img = DynamicImage::ImageRgb8(decoded);
                img.apply_orientation(orientation);
                Some(img.into_rgb8())
            }
            None => match load_from_memory(data) {
                Ok(mut img) => {
                    img.apply_orientation(orientation);
                    Some(img.into_rgb8())
                }
                Err(e) => {
                    eprintln!("[error] all JPEG decoders failed for {:?}: {}", filename, e);
                    None
                }
            },
        }
    })
}

/// Reads the EXIF orientation from raw bytes, without a full decode.
fn read_exif_orientation(data: &[u8]) -> Orientation {
    Reader::new()
        .read_raw(data.to_vec())
        .ok()
        .and_then(|ex| {
            ex.get_field(Tag::Orientation, In::PRIMARY)?
                .value
                .get_uint(0)
        })
        .map(orientation_from_tag)
        .unwrap_or(Orientation::NoTransforms)
}

fn orientation_from_tag(tag: u32) -> Orientation {
    match tag {
        2 => Orientation::FlipHorizontal,
        3 => Orientation::Rotate180,
        4 => Orientation::FlipVertical,
        5 => Orientation::Rotate90FlipH,
        6 => Orientation::Rotate270,
        7 => Orientation::Rotate270FlipH,
        8 => Orientation::Rotate90,
        _ => Orientation::NoTransforms,
    }
}

/// Decodes a JPEG with turbojpeg, scaling it down during decode when it's large.
fn decode_turbojpeg(data: &[u8]) -> Option<RgbImage> {
    let mut decompressor = Decompressor::new().ok()?;
    let header = decompressor.read_header(data).ok()?;

    let scaling = scaling_for(header.width.max(header.height));
    decompressor.set_scaling_factor(scaling).ok()?;

    let scaled = header.scaled(scaling);
    let mut buf = vec![0u8; scaled.width * scaled.height * 3];
    decompressor
        .decompress(
            data,
            Image {
                pixels: buf.as_mut_slice(),
                width: scaled.width,
                pitch: scaled.width * 3,
                height: scaled.height,
                format: PixelFormat::RGB,
            },
        )
        .ok()?;

    RgbImage::from_raw(scaled.width as u32, scaled.height as u32, buf)
}

fn scaling_for(max_dim: usize) -> ScalingFactor {
    if max_dim >= QUATER_DIM_SCALING {
        ScalingFactor::ONE_QUARTER
    } else if max_dim >= HALF_DIM_SCALING {
        ScalingFactor::ONE_HALF
    } else {
        ScalingFactor::ONE
    }
}

fn decode_other(data: &[u8], filename: &str) -> Option<RgbImage> {
    time_block!("decode other format", {
        let reader = match ImageReader::new(Cursor::new(data)).with_guessed_format() {
            Ok(r) => r,
            Err(e) => {
                eprintln!(
                    "[error] failed to determine image format for {:?}: {}",
                    filename, e
                );
                return None;
            }
        };

        let mut decoder = match reader.into_decoder() {
            Ok(d) => d,
            Err(e) => {
                eprintln!("[error] failed to create decoder for {:?}: {}", filename, e);
                return None;
            }
        };

        let orientation = decoder.orientation().unwrap_or(Orientation::NoTransforms);

        let mut img = match DynamicImage::from_decoder(decoder) {
            Ok(img) => img,
            Err(e) => {
                eprintln!(
                    "[error] failed to decode image content for {:?}: {}",
                    filename, e
                );
                return None;
            }
        };

        img.apply_orientation(orientation);
        Some(img.into_rgb8())
    })
}
