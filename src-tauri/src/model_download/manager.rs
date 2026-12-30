use crate::model_download::download::download_file;
use crate::models::models::ModelInfo;
use crate::models::state::AppState;
use crate::platform::taskbar::{clear_progress, set_progress};
use serde::Serialize;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use tauri::{AppHandle, Emitter, Manager};
use tauri_plugin_notification::NotificationExt;

#[derive(Default)]
pub struct DownloadLock(Arc<AtomicBool>);

struct DownloadGuard(Arc<AtomicBool>);

impl Drop for DownloadGuard {
    fn drop(&mut self) {
        self.0.store(false, Ordering::SeqCst);
    }
}

#[derive(Clone, Serialize)]
pub struct DownloadProgress {
    pub model_id: String,
    pub file_index: usize,
    pub file_count: usize,
    pub percent: u8,
}

#[derive(Clone, Serialize)]
pub struct DownloadOutcome {
    pub model_id: String,
    pub message: String,
}

pub fn is_installed(models_root: &Path, model: &ModelInfo) -> bool {
    let Some(folder) = Path::new(&model.image_model).parent() else {
        return false;
    };

    let dir = models_root.join(folder);

    model.download.files.iter().all(|f| {
        fs::metadata(dir.join(&f.path))
            .map(|m| m.is_file() && m.len() == f.size)
            .unwrap_or(false)
    })
}

pub fn any_installed(models_root: &Path, models: &[ModelInfo]) -> bool {
    models.iter().any(|m| is_installed(models_root, m))
}

pub fn download_model(
    models_root: &Path,
    model: &ModelInfo,
    on_progress: &mut dyn FnMut(usize, usize, u64, u64),
) -> Result<(), String> {
    let Some(folder) = Path::new(&model.image_model).parent() else {
        return Err(format!("invalid image_model path for {}", model.id));
    };

    let dir = models_root.join(folder);
    let count = model.download.files.len();

    for (index, file) in model.download.files.iter().enumerate() {
        let already_there = fs::metadata(dir.join(&file.path))
            .map(|m| m.is_file() && m.len() == file.size)
            .unwrap_or(false);

        if already_there {
            continue;
        }

        download_file(&model.download, file, &dir, &mut |done, total| {
            on_progress(index, count, done, total);
        })?;
    }

    Ok(())
}

fn download_and_activate(
    app: &AppHandle,
    models_root: &Path,
    model: &ModelInfo,
) -> Result<(), String> {
    let mut last: Option<(usize, u8)> = None;
    let hwnd = app.state::<AppState>().hwnd_get();

    download_model(models_root, model, &mut |index, count, done, total| {
        let percent = if total == 0 {
            100
        } else {
            (done * 100 / total) as u8
        };
        if last != Some((index, percent)) {
            last = Some((index, percent));
            let _ = app.emit(
                "model-download-progress",
                DownloadProgress {
                    model_id: model.id.clone(),
                    file_index: index,
                    file_count: count,
                    percent,
                },
            );
            set_progress(hwnd, percent as usize, 100);
        }
    })?;

    let state = app.state::<AppState>();
    let is_active = state
        .conn
        .lock()
        .map(|conn| crate::get_setting(&conn, "model_family") == model.id)
        .unwrap_or(false);

    if is_active {
        crate::state::load_models(&state)?;
        crate::watcher::startup_auto_index(
            Arc::clone(&state.image_session),
            Arc::clone(&state.conn),
            app.clone(),
        );
    }

    Ok(())
}

pub fn spawn_download(
    app: &AppHandle,
    models_root: PathBuf,
    model: ModelInfo,
) -> Result<(), String> {
    let flag = Arc::clone(&app.state::<DownloadLock>().0);

    if flag
        .compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst)
        .is_err()
    {
        return Err("Another model is already downloading.".to_string());
    }

    let guard = DownloadGuard(flag);
    let handle = app.clone();

    std::thread::spawn(move || {
        let outcome = download_and_activate(&handle, &models_root, &model);

        // Release the lock before reporting, so a new download can start as soon as the UI hears about this one.
        drop(guard);

        // Remove the taskbar progress bar whether the download worked or not.
        let hwnd = handle.state::<AppState>().hwnd_get();
        clear_progress(hwnd);

        match outcome {
            Ok(()) => {
                notify_download_complete(&handle, &model.name);
                let _ = handle.emit(
                    "model-download-complete",
                    DownloadOutcome {
                        model_id: model.id.clone(),
                        message: String::new(),
                    },
                );
            }
            Err(message) => {
                let _ = handle.emit(
                    "model-download-failed",
                    DownloadOutcome {
                        model_id: model.id.clone(),
                        message,
                    },
                );
            }
        }
    });

    Ok(())
}

fn notify_download_complete(app: &AppHandle, model_name: &str) {
    let enabled = app
        .state::<AppState>()
        .conn
        .lock()
        .map(|conn| crate::get_setting(&conn, "notify_on_complete") == "1")
        .unwrap_or(false);

    if !enabled {
        return;
    }

    let _ = app
        .notification()
        .builder()
        .title("Scout")
        .body(format!("{model_name} has finished downloading."))
        .show();
}
