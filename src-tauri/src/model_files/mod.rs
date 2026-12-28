pub mod download;
use crate::models::models::{ModelDownloadProgress, ModelInfo};
use crate::state::AppState;
use std::fs;
use std::path::Path;
use std::sync::Arc;
use tauri::{AppHandle, Emitter, Manager};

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

        download::download_file(&model.download, file, &dir, &mut |done, total| {
            on_progress(index, count, done, total);
        })?;
    }

    Ok(())
}

pub fn download_model_with_events(app: &AppHandle, models_root: &Path, model: &ModelInfo) {
    let mut last: Option<(usize, u8)> = None;

    let result = download_model(models_root, model, &mut |index, count, done, total| {
        let percent = if total == 0 {
            100
        } else {
            (done * 100 / total) as u8
        };
        if last != Some((index, percent)) {
            last = Some((index, percent));
            let _ = app.emit(
                "model-download-progress",
                ModelDownloadProgress {
                    file_index: index,
                    file_count: count,
                    percent,
                },
            );
        }
    });

    match result {
        Ok(()) => {
            let state = app.state::<AppState>();
            match crate::state::load_models(&state) {
                Ok(()) => {
                    crate::watcher::startup_auto_index(
                        Arc::clone(&state.image_session),
                        Arc::clone(&state.conn),
                        app.clone(),
                    );
                    let _ = app.emit("model-download-complete", &model.name);
                }
                Err(e) => {
                    let _ = app.emit("model-download-failed", e);
                }
            }
        }
        Err(e) => {
            let _ = app.emit("model-download-failed", e);
        }
    }
}
