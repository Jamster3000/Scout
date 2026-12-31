//! This module contains Tauri commands related to indexing directories and managing indexed images.

use crate::database::index as db_index;
use crate::database::performance_metrics as db_performance;
use crate::diagnostics::performance::record_performance;
use crate::indexer::index;
use crate::models::index::IndexProgress;
use crate::models::state::AppState;
use crate::platform::taskbar::{clear_progress, set_progress};
use tauri::{AppHandle, Emitter, Manager, State};

/// Indexes a directory and its subdirectories, emitting progress events to the frontend.
///
/// # Arguments
/// * `path` - The path of the directory to index.
/// * `app` - The Tauri application handle for emitting events.
///
/// # Returns
/// A `Result` containing a success message or an error string.
#[tauri::command]
pub async fn index_directory(path: String, app: AppHandle) -> Result<String, String> {
    let path_clone = path.clone();
    let app_task = app.clone();

    // Fetched before the indexer starts. If the query fails, indexing still runs, just without time estimates.
    let history = {
        let state = app.state::<AppState>();
        db_performance::get_historical_average(&state, "index")
            .ok()
            .flatten()
    };

    tokio::task::spawn_blocking(move || -> Result<(), String> {
        let state_ref = app_task.state::<AppState>();
        let mut session_guard = state_ref.image_session.lock().unwrap();
        let Some(session) = session_guard.as_mut() else {
            return Err(crate::state::NO_MODEL.to_string());
        };

        let thumbnail_size = db_index::read_thumbnail_size(&state_ref);

        let progress_app = app_task.clone();
        let run = index::index_directory(
            &path_clone,
            session,
            &state_ref,
            thumbnail_size,
            history,
            move |done, total, estimated_remaining_ms| {
                let _ = progress_app.emit(
                    "index-progress",
                    IndexProgress {
                        done,
                        total,
                        estimated_remaining_ms,
                    },
                );
                let hwnd = progress_app.state::<AppState>().hwnd_get();
                set_progress(hwnd, done, total);
            },
            app_task.clone(),
        );

        clear_progress(app_task.state::<AppState>().hwnd_get());

        // Release the session before recording, so the metric writes don't wait on indexing.
        drop(session_guard);

        for duration_ms in &run.durations_ms {
            let _ = record_performance(&state_ref, "index", run.avg_file_size, *duration_ms);
        }

        Ok(())
    })
    .await
    .map_err(|e: tokio::task::JoinError| e.to_string())??;

    let _ = app.emit("index-complete", ());

    Ok(format!("Indexing complete for {}", path))
}

/// Returns the count of indexed images for the current model family.
///
/// # Arguments
/// * `state` - The application state containing the database connection.
///
/// # Returns
/// A `Result` containing the count of indexed images or an error string.
#[tauri::command]
pub fn get_indexed_count(state: State<'_, AppState>) -> Result<i64, String> {
    db_index::get_indexed_count(&state)
}

/// Unindexes a folder and its subdirectories, removing all indexed images from the database.
///
/// # Arguments
/// * `path` - The path of the folder to unindex.
/// * `state` - The application state containing the database connection.
///
/// # Returns
/// A `Result` containing the number of deleted images or an error string.
#[tauri::command]
pub fn unindex_folder(path: String, app: AppHandle, state: State<AppState>) -> Result<i64, String> {
    let deleted = db_index::unindex_folder(&state, &path)?;

    let _ = app.emit("index-complete", ());

    Ok(deleted)
}
