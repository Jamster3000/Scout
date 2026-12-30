//! This module contains commands related to database operations, such as deleting images and clearing the database.

use crate::database::db;
use crate::database::watch_folders;
use crate::models::state::AppState;
use crate::time_block;
use tauri::{AppHandle, Emitter, State};

/// Deletes an image from the database based on its path.
///
/// # Arguments
/// * `path` - The path of the image to delete.
/// * `state` - The application state containing the database connection.
///
/// # Returns
/// * `Result<(), String>` - Returns `Ok(())` if the deletion was successful, or an error message if it failed.
#[tauri::command]
pub fn delete_from_db(
    path: String,
    app: AppHandle,
    state: State<'_, AppState>,
) -> Result<(), String> {
    db::delete_image_path(&state, path)?;

    let _ = app.emit("index-complete", ());

    Ok(())
}

/// Deletes an image from both the database and the filesystem based on its path.
///
/// # Arguments
/// * `path` - The path of the image to delete.
/// * `state` - The application state containing the database connection.
///
/// # Returns
/// * `Result<(), String>` - Returns `Ok(())` if the deletion was successful, or an error message if it failed.
#[tauri::command]
pub fn delete_from_system(
    path: String,
    app: AppHandle,
    state: State<'_, AppState>,
) -> Result<(), String> {
    db::delete_image_path(&state, path.clone())?;

    std::fs::remove_file(&path).map_err(|e: std::io::Error| e.to_string())?;

    let _ = app.emit("index-complete", ());

    Ok(())
}

/// Deletes a folder and all its contents from both the database and the filesystem based on its path.
///
/// # Arguments
/// * `path` - The path of the folder to delete.
/// * `state` - The application state containing the database connection.
///
/// # Returns
/// * `Result<i64, String>` - Returns the number of deleted files if successful, or an error message if it failed.
#[tauri::command]
pub fn delete_folder_from_system(
    path: String,
    app: AppHandle,
    state: State<AppState>,
) -> Result<i64, String> {
    let file_paths = db::get_folder_image_paths(&state, &path)?;
    let count = file_paths.len() as i64;

    for file_path in &file_paths {
        if let Err(e) = std::fs::remove_file(file_path) {
            eprintln!(
                "[delete_folder_from_system] failed to delete {:?}: {}",
                file_path, e
            );
        }
    }

    db::delete_folder_images(&state, &path)?;
    watch_folders::delete_watched_folder(&state, &path)?;

    let _ = app.emit("index-complete", ());

    Ok(count)
}

/// Clears the entire database by deleting all records from relevant tables and performing a VACUUM operation.
///
/// # Arguments
/// * `state` - The application state containing the database connection.
///
/// # Returns
/// * `Result<(), String>` - Returns `Ok(())` if the operation was successful, or an error message if it failed.
#[tauri::command]
pub fn clear_database(app: AppHandle, state: State<AppState>) -> Result<(), String> {
    time_block!("clear_database", {
        db::fresh_database(&state)?;
    });

    let _ = app.emit("index-complete", ());

    Ok(())
}
