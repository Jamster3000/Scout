//! This module contains commands related to thumbnail generation and retrieval.

use crate::indexer;
use crate::models::index::IndexProgress;
use crate::state::AppState;
use tauri::{AppHandle, Emitter, Manager, State};

/// Retrieves thumbnails for the given image paths from the database.
///
/// # Arguments
/// * `paths` - A vector of image paths for which to retrieve thumbnails.
/// * `state` - The application state containing the database connection.
///
/// # Returns
/// A Result containing a vector of tuples, each containing the image path, the thumbnail bytes, and an optional full-size image bytes if available, or an error message if not.
#[tauri::command]
pub fn get_thumbnails(
    paths: Vec<String>,
    state: State<AppState>,
) -> Result<Vec<(String, Vec<u8>, Option<Vec<u8>>)>, String> {
    let conn = state.conn.lock().map_err(|e| e.to_string())?;
    let results = crate::search::get_thumbnails(&paths, &conn);
    Ok(results)
}

/// Regenerates thumbnails for all indexed images in the database, using the specified size.
///
/// # Arguments
/// * `size` - The size of the thumbnails to generate.
/// * `app` - The application handle used to access the state and emit events.
///
/// # Returns
/// A Result indicating success or failure.
#[tauri::command]
pub async fn regenerate_thumbnails(size: u32, app: AppHandle) -> Result<(), String> {
    use rayon::prelude::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    tokio::task::spawn_blocking(move || {
        let state = app.state::<AppState>();
        let paths: Vec<String> = {
            let conn = state.conn.lock().unwrap();
            let mut stmt = conn.prepare("SELECT path FROM images").unwrap();
            stmt.query_map([], |r| r.get(0))
                .unwrap()
                .filter_map(|r| r.ok())
                .collect()
        };

        let total = paths.len();
        let done = AtomicUsize::new(0);

        // Tell the UI a job has started so the header shows "Re-indexing 0 / total"
        let _ = app.emit("reindex-started", total);
        let _ = app.emit(
            "index-progress",
            IndexProgress {
                done: 0,
                total,
                estimated_remaining_ms: None,
            },
        );

        let thumbs: Vec<(String, Vec<u8>)> = paths
            .par_iter()
            .filter_map(|path| {
                let thumb = indexer::generate_thumbnail(path, size);
                // Count every attempted image so the counter reaches total
                let n = done.fetch_add(1, Ordering::Relaxed) + 1;
                let _ = app.emit(
                    "index-progress",
                    IndexProgress {
                        done: n,
                        total,
                        estimated_remaining_ms: None,
                    },
                );
                thumb.map(|t| (path.clone(), t))
            })
            .collect();

        // Write all at once
        let conn = state.conn.lock().unwrap();
        for (path, bytes) in thumbs {
            conn.execute(
                "UPDATE images SET thumbnail = ?1 WHERE path = ?2",
                rusqlite::params![bytes, path],
            )
            .ok();
        }
        let _ = app.emit("index-complete", ());
    })
    .await
    .map_err(|e| e.to_string())?;
    Ok(())
}
