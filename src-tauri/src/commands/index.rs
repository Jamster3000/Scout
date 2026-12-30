//! This module contains Tauri commands related to indexing directories and managing indexed images.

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

    tokio::task::spawn_blocking(move || -> Result<(), String> {
        let state_ref = app_task.state::<AppState>();
        let mut session_guard = state_ref.image_session.lock().unwrap();
        let Some(session) = session_guard.as_mut() else {
            return Err(crate::state::NO_MODEL.to_string());
        };
        let conn = state_ref.conn.lock().unwrap();

        let thumbnail_size: u32 = conn
            .query_row(
                "SELECT value FROM settings WHERE key = 'thumbnail_size'",
                [],
                |r| r.get::<_, String>(0),
            )
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(224);

        let progress_app = app_task.clone();
        index::index_directory(
            &path_clone,
            session,
            &conn,
            thumbnail_size,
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
    let conn = state
        .conn
        .lock()
        .map_err(|e: std::sync::PoisonError<_>| e.to_string())?;
    let model_family = conn
        .query_row(
            "SELECT value FROM settings WHERE key = 'model_family'",
            [],
            |r| r.get::<_, String>(0),
        )
        .unwrap_or_else(|_| "CLIP ViT-B-16".to_string());
    let count: i64 = conn
        .query_row(
            "SELECT COUNT(*) FROM embeddings WHERE model_family = ?1",
            rusqlite::params![model_family],
            |r: &rusqlite::Row| r.get(0),
        )
        .map_err(|e: rusqlite::Error| e.to_string())?;
    Ok(count)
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
    let conn = state.conn.lock().map_err(|e| e.to_string())?;

    let like_pattern = format!("{}%", path.replace('\\', "/"));
    let like_pattern_win = format!("{}%", path);

    let deleted: i64 = conn
        .query_row(
            "SELECT COUNT(*) FROM images WHERE path LIKE ?1 OR path LIKE ?2",
            rusqlite::params![like_pattern, like_pattern_win],
            |r| r.get(0),
        )
        .unwrap_or(0);

    conn.execute(
        "DELETE FROM images WHERE path LIKE ?1 OR path LIKE ?2",
        rusqlite::params![like_pattern, like_pattern_win],
    )
    .map_err(|e| e.to_string())?;

    conn.execute(
        "DELETE FROM watched_folders WHERE path = ?1",
        rusqlite::params![path],
    )
    .map_err(|e| e.to_string())?;

    let _ = app.emit("index-complete", ());

    Ok(deleted)
}
