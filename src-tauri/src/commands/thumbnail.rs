//! This module contains commands related to thumbnail generation and retrieval.

use crate::database::db;
use crate::database::thumbnails::{self, ThumbnailUpdate};
use crate::indexer::resize::generate_thumbnail;
use crate::models::index::IndexProgress;
use crate::models::state::AppState;
use std::collections::HashMap;
use tauri::ipc::Response;
use tauri::{AppHandle, Emitter, Manager, State};

/// Stored thumbnail and raw preview for each path, keyed by path.
type ThumbnailMap = HashMap<String, (Vec<u8>, Option<Vec<u8>>)>;

#[tauri::command]
pub fn get_thumbnails(paths: Vec<String>, state: State<AppState>) -> Result<Response, String> {
    let rows = thumbnails::get_thumbnail_rows(&state, &paths)?;

    let by_path: ThumbnailMap = rows
        .into_iter()
        .map(|(path, thumb, raw)| (path, (thumb, raw)))
        .collect();

    let mut out: Vec<u8> = Vec::new();
    for path in &paths {
        let (thumb, raw) = by_path.get(path).cloned().unwrap_or((Vec::new(), None));
        let raw = raw.unwrap_or_default();
        out.extend_from_slice(&(thumb.len() as u32).to_le_bytes());
        out.extend_from_slice(&(raw.len() as u32).to_le_bytes());
        out.extend_from_slice(&thumb);
        out.extend_from_slice(&raw);
    }

    Ok(Response::new(out))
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

    tokio::task::spawn_blocking(move || -> Result<(), String> {
        let state = app.state::<AppState>();
        let paths = db::get_all_image_paths(&state)?;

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

        let thumbs: Vec<ThumbnailUpdate> = paths
            .par_iter()
            .filter_map(|path| {
                let thumb = generate_thumbnail(path, size);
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
        thumbnails::save_thumbnails(&state, &thumbs)?;
        let _ = app.emit("index-complete", ());
        Ok(())
    })
    .await
    .map_err(|e| e.to_string())?
}
