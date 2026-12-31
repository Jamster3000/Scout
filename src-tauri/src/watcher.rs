//! This module provides functionality for automatically indexing image files in specified folders and watching for file changes to update the database accordingly.
//!
//! It includes functions to check if a file is an image, if it is already indexed, and to retrieve folders marked for automatic indexing. The module also handles emitting progress events to the Tauri application during indexing operations.

use crate::config::{DEBOUNCE_TIME, EXTENSIONS};
use crate::database::db;
use crate::database::index::{is_image_indexed, read_thumbnail_size};
use crate::database::settings as db_settings;
use crate::database::watch_folders::{get_auto_index_folders, mark_folder_indexed};
use crate::indexer::index;
use crate::models::index::IndexProgress;
use crate::models::state::AppState;
use notify_debouncer_mini::{DebounceEventResult, new_debouncer, notify::RecursiveMode};
use ort::session::Session;
use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tauri::{AppHandle, Emitter, Manager};

/// Checks if the given path has an image file extension that isn't excluded in settings.
///
/// # Arguments
/// * `path` - The file path to check.
/// * `state` - The application state, used to read the excluded file types.
///
/// # Returns
/// * `bool` - `true` if the file has a recognized image extension and isn't excluded, `false` otherwise.
fn is_image(path: &Path, state: &AppState) -> bool {
    let excluded_types = db_settings::get_excluded_file_types(state);
    path.extension()
        .and_then(|e| e.to_str())
        .map(|e| {
            let ext = e.to_lowercase();
            EXTENSIONS.contains(&ext.as_str()) && !excluded_types.contains(&ext)
        })
        .unwrap_or(false)
}

/// Starts the automatic indexing process for folders marked with the auto_index flag in the database.
///
/// This function spawns a new thread that waits briefly, then indexes each auto-index folder in turn,
/// emitting progress events to the application. It does nothing if no model is loaded yet.
///
/// # Arguments
/// * `image_session` - The ONNX runtime session, shared with the rest of the app.
/// * `app` - An `AppHandle` that gives access to the application state and allows emitting events.
pub fn startup_auto_index(image_session: Arc<Mutex<Option<Session>>>, app: AppHandle) {
    std::thread::spawn(move || {
        std::thread::sleep(Duration::from_secs(2));

        let state = app.state::<AppState>();

        if image_session.lock().unwrap().is_none() {
            eprintln!("[watcher] no model loaded, skipping auto-index");
            return;
        }

        let folders = get_auto_index_folders(&state);
        if folders.is_empty() {
            return;
        }

        for folder in folders {
            let app_clone = app.clone();
            let mut session_guard = image_session.lock().unwrap();
            let Some(session) = session_guard.as_mut() else {
                return;
            };

            let thumbnail_size = read_thumbnail_size(&state);

            index::index_directory(
                &folder,
                session,
                &state,
                thumbnail_size,
                None,
                |done, total, estimated_remaining_ms| {
                    let _ = app_clone.emit(
                        "index-progress",
                        IndexProgress {
                            done,
                            total,
                            estimated_remaining_ms,
                        },
                    );
                },
                app.clone(),
            );
            drop(session_guard);

            if let Err(e) = mark_folder_indexed(&state, &folder) {
                eprintln!("[watcher] failed to record last_indexed for {folder}: {e}");
            }

            let _ = app.emit("index-complete", ());
        }
    });
}

/// Starts watching for file changes in folders marked with the auto_index flag and updates the database accordingly.
///
/// This function spawns a new thread that monitors the auto-index folders for file changes. Newly added
/// images are indexed, and deleted images are removed from the database.
///
/// # Arguments
/// * `image_session` - The ONNX runtime session, shared with the rest of the app.
/// * `app` - An `AppHandle` that gives access to the application state and allows emitting events.
pub fn start_watching(image_session: Arc<Mutex<Option<Session>>>, app: AppHandle) {
    std::thread::spawn(move || {
        let session_for_handler = Arc::clone(&image_session);
        let app_for_handler = app.clone();

        //debounce/wait seconds before actually triggering event handlers
        let mut debouncer = new_debouncer(
            Duration::from_secs(DEBOUNCE_TIME),
            move |result: DebounceEventResult| {
                let events = match result {
                    Ok(events) => events,
                    Err(e) => {
                        eprintln!("[watcher] error: {:?}", e);
                        return;
                    }
                };

                let state = app_for_handler.state::<AppState>();

                for event in events {
                    let path: PathBuf = event.path;

                    // Handle file deletion/removal - check if file no longer exists
                    if !path.exists() {
                        if !is_image(&path, &state) {
                            continue;
                        }
                        eprintln!("[watcher] Deleting from DB: {:?}", path);
                        match db::delete_image_path(&state, path.to_string_lossy().into_owned()) {
                            Ok(()) => eprintln!("[watcher] Deleted from DB"),
                            Err(e) => eprintln!("[watcher] Delete failed: {}", e),
                        }
                        let _ = app_for_handler.emit("index-complete", ());
                        continue;
                    }

                    // Handle file creation/modification
                    if !is_image(&path, &state) {
                        continue;
                    }
                    if is_image_indexed(&state, &path.to_string_lossy()) {
                        continue;
                    }

                    let parent = path
                        .parent()
                        .map(|p| p.to_path_buf())
                        .unwrap_or_else(|| path.clone());

                    let mut session_guard = session_for_handler.lock().unwrap();
                    let Some(session) = session_guard.as_mut() else {
                        continue;
                    };

                    let thumbnail_size = read_thumbnail_size(&state);

                    let app_clone = app_for_handler.clone();
                    index::index_directory(
                        parent.to_str().unwrap_or(""),
                        session,
                        &state,
                        thumbnail_size,
                        None,
                        |done, total, estimated_remaining_ms| {
                            let _ = app_clone.emit(
                                "index-progress",
                                IndexProgress {
                                    done,
                                    total,
                                    estimated_remaining_ms,
                                },
                            );
                        },
                        app_for_handler.clone(),
                    );
                    drop(session_guard);
                    let _ = app_for_handler.emit("index-complete", ());
                }
            },
        )
        .unwrap();

        let mut watched: HashSet<String> = HashSet::new();

        loop {
            let state = app.state::<AppState>();

            for folder in get_auto_index_folders(&state) {
                if watched.insert(folder.clone()) {
                    debouncer
                        .watcher()
                        .watch(Path::new(&folder), RecursiveMode::Recursive)
                        .ok();
                }
            }

            std::thread::sleep(Duration::from_secs(2));
        }
    });
}
