use crate::config::JPEG_QUALITY;
use crate::models::models::ModelInfo;
use crate::time_block;
use fast_image_resize::{
    images::Image, FilterType as FirFilter, PixelType, ResizeAlg, ResizeOptions, Resizer,
};
use std::sync::LazyLock;

static THUMB_RESIZE_OPTS: LazyLock<ResizeOptions> =
    LazyLock::new(|| ResizeOptions::new().resize_alg(ResizeAlg::Convolution(FirFilter::Box)));

static EMBED_RESIZE_OPTS: LazyLock<ResizeOptions> =
    LazyLock::new(|| ResizeOptions::new().resize_alg(ResizeAlg::Nearest));

thread_local! {
    pub static RESIZER: std::cell::RefCell<Resizer> = std::cell::RefCell::new(Resizer::new());
    pub static COMPRESSOR: std::cell::RefCell<turbojpeg::Compressor> = std::cell::RefCell::new(
        turbojpeg::Compressor::new().expect("failed to create turbojpeg compressor")
    );
    static CHW_BUF: std::cell::RefCell<Vec<f32>> = std::cell::RefCell::new(Vec::new());
}

/// Everything the pipeline needs to prepare an image for a model. Built from models.json.
#[derive(Clone, Copy)]
pub struct ModelSpec {
    pub size: usize,
    pub mean: [f32; 3],
    pub std: [f32; 3],
}

impl ModelSpec {
    pub fn from_info(info: &ModelInfo) -> Self {
        Self {
            size: info.image_size,
            mean: info.normalization.mean,
            std: info.normalization.std,
        }
    }
}

pub fn generate_thumbnail(path: &str, size: u32) -> Option<Vec<u8>> {
    let data = std::fs::read(path).ok()?;

    let img = if data.starts_with(&[0xFF, 0xD8]) {
        time_block!("decode JPEG", {
            let mut decompressor = turbojpeg::Decompressor::new().ok()?;
            let header = decompressor.read_header(&data).ok()?;
            let w = header.width;
            let h = header.height;
            let mut buf = vec![0u8; w * h * 3];
            let img = turbojpeg::Image {
                pixels: buf.as_mut_slice(),
                width: w,
                pitch: w * 3,
                height: h,
                format: turbojpeg::PixelFormat::RGB,
            };
            decompressor.decompress(&data, img).ok()?;
            image::RgbImage::from_raw(w as u32, h as u32, buf)?
        })
    } else {
        time_block!("decode other format (generic)", {
            image::load_from_memory(&data).ok()?.into_rgb8()
        })
    };

    let (w, h) = img.dimensions();
    encode_thumbnail(img.into_raw(), w, h, size)
}

pub fn resize_and_embed(
    rgb: image::RgbImage,
    w: u32,
    h: u32,
    thumbnail_size: u32,
    filename: &str,
    spec: ModelSpec,
) -> Option<(Vec<f32>, Vec<u8>)> {
    time_block!("resizer pipeline total", {
        RESIZER.with(|r| {
            let mut resizer = r.borrow_mut();

            let src_img = time_block!("prepare src_img", {
                let pre_scale_limit =
                    (thumbnail_size.max(spec.size as u32) as f32 * 1.5).round() as u32;

                if w > pre_scale_limit || h > pre_scale_limit {
                    let scale = (pre_scale_limit as f32 / w.max(h) as f32).min(1.0);
                    let pre_w = ((w as f32 * scale) as u32).max(1);
                    let pre_h = ((h as f32 * scale) as u32).max(1);

                    let src = match Image::from_vec_u8(w, h, rgb.into_raw(), PixelType::U8x3) {
                        Ok(img) => img,
                        Err(e) => {
                            eprintln!(
                                "[error] failed to create source image buffer for {:?}: {}",
                                filename, e
                            );
                            return None;
                        }
                    };
                    let mut pre = Image::new(pre_w, pre_h, PixelType::U8x3);
                    match resizer.resize(&src, &mut pre, &*EMBED_RESIZE_OPTS) {
                        Ok(_) => pre,
                        Err(e) => {
                            eprintln!("[error] failed to pre-resize image {:?}: {}", filename, e);
                            return None;
                        }
                    }
                } else {
                    match Image::from_vec_u8(w, h, rgb.into_raw(), PixelType::U8x3) {
                        Ok(img) => img,
                        Err(e) => {
                            eprintln!(
                                "[error] failed to create source image buffer for {:?}: {}",
                                filename, e
                            );
                            return None;
                        }
                    }
                }
            });

            let mut thumb_dst = Image::new(thumbnail_size, thumbnail_size, PixelType::U8x3);
            time_block!("resize thumbnail", {
                if let Err(e) = resizer.resize(&src_img, &mut thumb_dst, &*THUMB_RESIZE_OPTS) {
                    eprintln!(
                        "[error] failed to resize thumbnail for {:?}: {}",
                        filename, e
                    );
                    return None;
                }
            });

            let thumb_raw: Vec<u8> = thumb_dst.into_vec();

            let embed_owned: Option<Vec<u8>> = if thumbnail_size as usize == spec.size {
                None
            } else {
                let mut dst = Image::new(spec.size as u32, spec.size as u32, PixelType::U8x3);
                time_block!("resize embedding", {
                    if let Err(e) = resizer.resize(&src_img, &mut dst, &*EMBED_RESIZE_OPTS) {
                        eprintln!(
                            "[error] failed to resize embedding image for {:?}: {}",
                            filename, e
                        );
                        return None;
                    }
                });
                Some(dst.into_vec())
            };

            let embed_raw: &[u8] = embed_owned.as_deref().unwrap_or(&thumb_raw);
            let chw = normalize_for_model(embed_raw, spec);

            let thumb_buf = time_block!("encode thumbnail", {
                encode_thumbnail(thumb_raw, thumbnail_size, thumbnail_size, thumbnail_size)?
            });

            Some((chw, thumb_buf))
        })
    })
}

pub fn encode_thumbnail(raw_pixels: Vec<u8>, w: u32, h: u32, _size: u32) -> Option<Vec<u8>> {
    let width = w as usize;
    let height = h as usize;
    let img = turbojpeg::Image {
        pixels: raw_pixels.as_slice(),
        width,
        pitch: width * 3,
        height,
        format: turbojpeg::PixelFormat::RGB,
    };
    COMPRESSOR.with(|c| {
        let mut compressor = c.borrow_mut();
        compressor.set_quality(JPEG_QUALITY as i32).ok()?;
        compressor.compress_to_vec(img).ok()
    })
}

fn normalize_for_model(raw: &[u8], spec: ModelSpec) -> Vec<f32> {
    let plane = spec.size * spec.size;

    // pixel_out = pixel_u8 * (1 / (255 * std)) + (-mean / std)
    let div_factors = [
        1.0 / (255.0 * spec.std[0]),
        1.0 / (255.0 * spec.std[1]),
        1.0 / (255.0 * spec.std[2]),
    ];
    let offsets = [
        -spec.mean[0] / spec.std[0],
        -spec.mean[1] / spec.std[1],
        -spec.mean[2] / spec.std[2],
    ];

    CHW_BUF.with(|buf| {
        let mut chw = buf.borrow_mut();
        chw.resize(3 * plane, 0.0);
        let (r_slice, rest) = chw.split_at_mut(plane);
        let (g_slice, b_slice) = rest.split_at_mut(plane);

        for (i, px) in raw.chunks_exact(3).enumerate() {
            r_slice[i] = (px[0] as f32).mul_add(div_factors[0], offsets[0]);
            g_slice[i] = (px[1] as f32).mul_add(div_factors[1], offsets[1]);
            b_slice[i] = (px[2] as f32).mul_add(div_factors[2], offsets[2]);
        }

        chw.clone()
    })
}

pub fn resize_for_embedding_only(
    rgb: image::RgbImage,
    w: u32,
    h: u32,
    filename: &str,
    spec: ModelSpec,
) -> Option<Vec<f32>> {
    RESIZER.with(|r| {
        let mut resizer = r.borrow_mut();

        let pre_scale_limit = (spec.size as f32 * 1.5).round() as u32;

        let src_img = if w > pre_scale_limit || h > pre_scale_limit {
            let scale = (pre_scale_limit as f32 / w.max(h) as f32).min(1.0);
            let pre_w = ((w as f32 * scale) as u32).max(1);
            let pre_h = ((h as f32 * scale) as u32).max(1);

            let src = match Image::from_vec_u8(w, h, rgb.into_raw(), PixelType::U8x3) {
                Ok(img) => img,
                Err(e) => {
                    eprintln!(
                        "[error] failed to create source image buffer for {:?}: {}",
                        filename, e
                    );
                    return None;
                }
            };
            let mut pre = Image::new(pre_w, pre_h, PixelType::U8x3);
            match resizer.resize(&src, &mut pre, &*EMBED_RESIZE_OPTS) {
                Ok(_) => pre,
                Err(e) => {
                    eprintln!("[error] failed to pre-resize image {:?}: {}", filename, e);
                    return None;
                }
            }
        } else {
            match Image::from_vec_u8(w, h, rgb.into_raw(), PixelType::U8x3) {
                Ok(img) => img,
                Err(e) => {
                    eprintln!(
                        "[error] failed to create source image buffer for {:?}: {}",
                        filename, e
                    );
                    return None;
                }
            }
        };

        let mut dst = Image::new(spec.size as u32, spec.size as u32, PixelType::U8x3);
        if let Err(e) = resizer.resize(&src_img, &mut dst, &*EMBED_RESIZE_OPTS) {
            eprintln!(
                "[error] failed to resize for embedding {:?}: {}",
                filename, e
            );
            return None;
        }

        Some(normalize_for_model(&dst.into_vec(), spec))
    })
}
