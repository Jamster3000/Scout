use serde::{Serialize, Deserialize};

#[derive(Serialize, Deserialize, Clone)]
pub struct IndexProgress {
    pub done: usize,
    pub total: usize,
    pub estimated_remaining_ms: Option<i64>,
}