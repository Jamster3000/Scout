use serde::{Deserialize, Serialize};

#[derive(Serialize, Deserialize, Clone)]
pub struct FolderInfo {
    pub path: String,
    pub auto_index: bool,
    pub last_indexed: Option<i64>,
    pub image_count: i64,
    pub last_image_path: Option<String>,
}
