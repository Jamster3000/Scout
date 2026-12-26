use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicIsize;
use std::sync::{Arc, Mutex};

use crate::commands::misc::resolve_model;
use ort::environment::Environment;
use ort::session::Session;
use rusqlite::Connection;
use tokenizers::Tokenizer;

pub struct AppState {
    pub ort_env: Environment,
    pub image_session: Arc<Mutex<Session>>,
    pub text_session: Arc<Mutex<Session>>,
    pub conn: Arc<Mutex<Connection>>,
    pub tokenizer: Arc<Mutex<Tokenizer>>,
    pub hwnd: AtomicIsize,
    pub models_dir: PathBuf,
}

impl AppState {
    pub fn hwnd_set(&self, hwnd: isize) {
        self.hwnd.store(hwnd, std::sync::atomic::Ordering::Relaxed);
    }

    pub fn hwnd_get(&self) -> isize {
        self.hwnd.load(std::sync::atomic::Ordering::Relaxed)
    }
}

/// Loads the tokenizer for a model family from its catalogue entry.
///
/// # Arguments
/// * `models_dir` - The folder that holds the exported models.
/// * `family` - The model family, such as "MetaCLIP2". Unknown families fall back to CLIP.
///
/// # Returns
/// * `Ok(Tokenizer)` - The tokenizer loaded from the model's tokenizer.json.
/// * `Err(String)` - A message if the file is missing or invalid.
pub fn load_tokenizer(models_dir: &Path, family: &str) -> Result<Tokenizer, String> {
    let info = resolve_model(family);
    let path = models_dir.join(info.tokenizer.replace("/", std::path::MAIN_SEPARATOR_STR));
    Tokenizer::from_file(&path)
        .map_err(|e| format!("failed to load tokenizer {}: {e}", path.display()))
}
