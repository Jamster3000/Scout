use serde::{Deserialize, Serialize};

pub const MODELS_JSON: &str = include_str!("../../data/models.json");

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct Normalization {
    pub mean: [f32; 3],
    pub std: [f32; 3],
}

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct DownloadFile {
    pub path: String,
    pub size: u64,
    pub sha256: String,
}

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct Download {
    pub repo: String,
    pub revision: String,
    pub files: Vec<DownloadFile>,
}

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct ModelInfo {
    pub id: String,
    pub name: String,
    pub description: String,
    pub trade_offs: String,
    pub image_model: String,
    pub text_model: String,
    pub tokenizer: String,
    pub image_size: usize,
    pub embedding_dim: usize,
    pub context_length: usize,
    pub text_inputs: Vec<String>,
    pub normalization: Normalization,
    pub download: Download,
}

/// What the model manager shows for one model.
#[derive(Serialize)]
pub struct ModelStatus {
    pub id: String,
    pub name: String,
    pub description: String,
    pub trade_offs: String,
    pub installed: bool,
    pub active: bool,
    pub size_bytes: u64,
}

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
