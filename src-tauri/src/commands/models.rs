use serde::{Serialize, Deserialize};

#[derive(Serialize, Deserialize, Clone)]
pub struct IndexProgress {
    pub done: usize,
    pub total: usize,
    pub estimated_remaining_ms: Option<i64>,
}

#[derive(Serialize, Deserialize, Clone)]
pub struct FolderInfo {
    pub path: String,
    pub auto_index: bool,
    pub last_indexed: Option<i64>,
    pub image_count: i64,
    pub last_image_path: Option<String>
}