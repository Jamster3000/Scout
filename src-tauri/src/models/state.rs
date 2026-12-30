use ort::environment::Environment;
use ort::session::Session;
use rusqlite::Connection;
use std::path::PathBuf;
use std::sync::atomic::AtomicIsize;
use std::sync::{Arc, Mutex};
use tokenizers::Tokenizer;

pub struct AppState {
    pub ort_env: Environment,
    pub image_session: Arc<Mutex<Option<Session>>>,
    pub text_session: Arc<Mutex<Option<Session>>>,
    pub tokenizer: Arc<Mutex<Option<Tokenizer>>>,
    pub conn: Arc<Mutex<Connection>>,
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
