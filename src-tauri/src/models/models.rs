use serde::{Deserialize, Serialize};

pub const MODELS_JSON: &str = include_str!("../../data/models.json");

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct Normalization {
    pub mean: [f32; 3],
    pub std: [f32; 3],
}

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct ModelInfo {
    pub id: String,
    pub name: String,
    pub description: String,
    pub image_model: String,
    pub text_model: String,
    pub tokenizer: String,
    pub image_size: usize,
    pub embedding_dim: usize,
    pub context_length: usize,
    pub text_inputs: Vec<String>,
    pub normalization: Normalization,
}
