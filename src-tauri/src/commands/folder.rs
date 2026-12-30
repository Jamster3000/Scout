//! This module contains commands related to folder management,
//! including saving folders, retrieving watched folders, and getting folder statistics.

use crate::database::watch_folders;
use crate::models::folder::FolderInfo;
use crate::models::state::AppState;
use tauri::State;

/// Opens the specified folder in the system's file explorer.
///
/// # Arguments
/// * `path` - A string representing the path of the folder to be opened.
///
/// # Returns
/// * `Result<(), String>` - Returns `Ok(())` if the folder was successfully opened, otherwise returns an error message as a `String`.
#[tauri::command]
pub fn show_in_folder(path: String) -> Result<(), String> {
    #[cfg(target_os = "windows")]
    std::process::Command::new("explorer")
        .args(["/select,", &path])
        .spawn()
        .map_err(|e: std::io::Error| e.to_string())?;
    Ok(())
}

/// Saves a folder to the database.
///
/// # Arguments
/// * `path` - A string representing the path of the folder to be saved.
/// * `auto_index` - A boolean indicating whether the folder should be automatically indexed.
/// * `state` - A reference to the application state containing the database connection.
///
/// # Returns
/// * `Result<(), String>` - Returns `Ok(())` if the folder was successfully saved, otherwise returns an error message as a `String`.
#[tauri::command]
pub fn save_folder(path: String, auto_index: bool, state: State<AppState>) -> Result<(), String> {
    watch_folders::save_watched_folders(&state, path, auto_index)
}

/// Retrieves statistics for each watched folder, including the number of images and the last indexed image path.
///
/// # Arguments
/// * `state` - A reference to the application state containing the database connection.
///
/// # Returns
/// * `Result<Vec<FolderInfo>, String>` - Returns a vector of `FolderInfo` structs containing folder statistics if successful, otherwise returns an error message as a `String`.
#[tauri::command]
pub fn get_folder_stats(state: State<AppState>) -> Result<Vec<FolderInfo>, String> {
    watch_folders::get_folder_stats(&state)
}

/// Updates the auto_index status of a specified folder in the database.
///
/// # Arguments
/// * `path` - A string representing the path of the folder to be updated.
/// * `auto_index` - A boolean indicating the new auto_index status for the folder.
/// * `state` - A reference to the application state containing the database connection.
///
/// # Returns
/// * `Result<(), String>` - Returns `Ok(())` if the folder's auto_index status was successfully updated, otherwise returns an error message as a `String`.
#[tauri::command]
pub fn set_folder_auto_index(
    path: String,
    auto_index: bool,
    state: State<AppState>,
) -> Result<(), String> {
    watch_folders::update_watch_folder_status(&state, auto_index, path)
}
