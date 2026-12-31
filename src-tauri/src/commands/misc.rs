//! This module contains miscellaneous commands that don't fit into other categories.

use crate::database::{db, embeddings, feedback, settings};
use crate::models::index::IndexProgress;
use crate::models::models::{MODELS_JSON, ModelInfo, ModelSpec};
use crate::models::state::AppState;
use crate::search;
use tauri::{AppHandle, Emitter, Manager, State};

/// Opens the given path in the system's file explorer. Currently only implemented for Windows.
///
/// # Arguments
/// * `path` - The path to open in the file explorer.
///
/// # Returns
/// * `Ok(())` if the path was successfully opened.
#[tauri::command]
pub fn open_path(path: String) -> Result<(), String> {
    #[cfg(target_os = "windows")]
    std::process::Command::new("explorer")
        .arg(&path)
        .spawn()
        .map_err(|e: std::io::Error| e.to_string())?;
    Ok(())
}

/// Finds similar images to the given image path using the current model and embeddings.
///
/// # Arguments
/// * `path` - The path of the image to find similar images for.
/// * `state` - The application state containing the database connection.
///
/// # Returns
/// * `Ok(Vec<(String, f32, f32)>)` - A vector of tuples containing the similar image paths and their similarity scores.
#[tauri::command]
pub fn find_similar(
    path: String,
    state: State<AppState>,
) -> Result<Vec<(String, f32, f32)>, String> {
    let conn = state.conn.lock().map_err(|e| e.to_string())?;
    let results = search::similar::find_similar(&path, &conn, 20);
    Ok(results)
}

/// Marks feedback for a given image and query in the database. If feedback already exists, it updates the signal value.
///
/// # Arguments
/// * `path` - The path of the image for which feedback is being provided.
/// * `query` - The query string associated with the feedback.
/// * `signal` - The feedback signal value (e.g., positive or negative).
/// * `state` - The application state containing the database connection.
///
/// # Returns
/// * `Ok(())` if the feedback was successfully marked or updated.
#[tauri::command]
pub fn mark_feedback(
    path: String,
    query: String,
    signal: i32,
    state: State<AppState>,
) -> Result<(), String> {
    feedback::insert_feedback(&state, path, query, signal)
}

/// Reloads the model sessions based on the current settings in the database.
///
/// If embeddings for the current model family do not exist, it re-embeds all images.
///
/// # Arguments
/// * `app` - The Tauri application handle used to access the state and emit events.
///
/// # Returns
/// * `Ok(())` if the model was successfully reloaded and embeddings were processed.
#[tauri::command]
pub async fn reload_model(app: AppHandle) -> Result<(), String> {
    tokio::task::spawn_blocking(move || -> Result<(), String> {
        let state = app.state::<AppState>();

        crate::state::load_models(&state)?;

        let model_family = settings::get_settings_model_family(&state)?;

        let existing_count = embeddings::get_settings_embeddings(&state, model_family.clone())?;

        if existing_count > 0 {
            eprintln!(
                "[reload_model] {} embeddings found for '{}', skipping re-index",
                existing_count, model_family
            );
            let _ = app.emit("index-complete", ());
            return Ok(());
        }

        // No embeddings for this model yet - re-embed all images without touching thumbnails
        let spec = ModelSpec::from_info(&resolve_model(&model_family));

        let paths = db::get_all_image_paths(&state)?;

        let total = paths.len();
        let reindex_start = std::time::Instant::now();

        let _ = app.emit("reindex-started", total);
        let _ = app.emit(
            "index-progress",
            IndexProgress {
                done: 0,
                total,
                estimated_remaining_ms: None,
            },
        );

        for (done, path) in paths.iter().enumerate() {
            if let Some(pixels) =
                crate::indexer::decode::load_image_for_embedding(std::path::Path::new(path), spec)
            {
                let embedding = {
                    let mut session_guard = state
                        .image_session
                        .lock()
                        .map_err(|e: std::sync::PoisonError<_>| e.to_string())?;
                    let session = session_guard.as_mut().ok_or(crate::state::NO_MODEL)?;
                    crate::indexer::embed::run_batch(session, &pixels, 1, spec.size)
                };

                embeddings::insert_embeddings(
                    &state,
                    path.clone(),
                    model_family.clone(),
                    embedding,
                )?;

                let done_count = done + 1;
                let estimate = if done_count >= 5 {
                    let elapsed_ms = reindex_start.elapsed().as_millis() as i64;
                    let ms_per_item = elapsed_ms / done_count as i64;
                    Some(ms_per_item * (total - done_count) as i64)
                } else {
                    None
                };

                let _ = app.emit(
                    "index-progress",
                    IndexProgress {
                        done: done_count,
                        total,
                        estimated_remaining_ms: estimate,
                    },
                );
            }
        }

        let _ = app.emit("index-complete", ());
        Ok(())
    })
    .await
    .map_err(|e| e.to_string())?
}

pub fn load_models() -> Result<Vec<ModelInfo>, String> {
    serde_json::from_str(MODELS_JSON).map_err(|e| format!("models.json is invalid: {e}"))
}

#[tauri::command]
pub fn get_available_models() -> Result<Vec<ModelInfo>, String> {
    load_models()
}

pub fn resolve_model(family: &str) -> ModelInfo {
    let models = load_models().expect("models.json must be valid");
    match models.iter().find(|m| m.id == family).cloned() {
        Some(model) => model,
        None => {
            eprintln!("[models] unknown model family '{}', using default", family);
            models
                .into_iter()
                .next()
                .expect("models.json must not be empty")
        }
    }
}
