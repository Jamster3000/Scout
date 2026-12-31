use serde::{Deserialize, Serialize};
use std::time::Instant;

#[derive(Serialize, Deserialize, Clone)]
pub struct IndexProgress {
    pub done: usize,
    pub total: usize,
    pub estimated_remaining_ms: Option<i64>,
}

pub struct IndexRun {
    pub avg_file_size: i32,
    pub durations_ms: Vec<i64>,
}

pub struct DecodedImage {
    pub index: usize,
    pub pixels: Vec<f32>,
    pub thumbnail: Vec<u8>,
    pub aspect_ratio: f32,
    pub raw_preview: Option<Vec<u8>>,
    pub started: Instant,
}

#[derive(Default)]
pub struct PendingBatch {
    pub indices: Vec<usize>,
    pub pixels: Vec<Vec<f32>>,
    pub thumbnails: Vec<Vec<u8>>,
    pub aspect_ratios: Vec<f32>,
    pub raw_previews: Vec<Option<Vec<u8>>>,
}

impl PendingBatch {
    pub fn push(&mut self, image: DecodedImage) {
        self.indices.push(image.index);
        self.pixels.push(image.pixels);
        self.thumbnails.push(image.thumbnail);
        self.aspect_ratios.push(image.aspect_ratio);
        self.raw_previews.push(image.raw_preview);
    }

    pub fn len(&self) -> usize {
        self.pixels.len()
    }
}
