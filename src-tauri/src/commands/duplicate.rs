//! This module contains commands for finding and removing duplicate images in the database.

use crate::database::db;
use crate::duplicate::{find_groups, load_embeddings, paths_to_remove};
use crate::models::state::AppState;
use crate::{time_block, time_end, time_start};
use tauri::{AppHandle, Emitter, Manager};

/// Finds duplicate images in the database based on their embeddings and returns groups of duplicate image paths.
///
/// # Arguments
/// * `app` - A handle to the Tauri application, used to access the application state.
///
/// # Returns
/// * `Result<Vec<Vec<String>>, String>` - A result containing a vector of vectors, where each inner vector contains the paths of images that are duplicates of each other, or an error message if the operation fails.
#[tauri::command]
pub async fn find_duplicates(app: AppHandle) -> Result<Vec<Vec<String>>, String> {
    tokio::task::spawn_blocking(move || -> Result<Vec<Vec<String>>, String> {
        let state = app.state::<AppState>();
        let conn = state.conn.lock().map_err(|e| e.to_string())?;

        time_start!(t_dup);

        let images = time_block!(
            "find_duplicates: load embeddings",
            load_embeddings(&conn).map_err(|e| e.to_string())?
        );
        eprintln!(
            "[timing] find_duplicates: {} embeddings loaded",
            images.len()
        );

        let groups = time_block!("find_duplicates: pairwise comparison", find_groups(&images));
        eprintln!(
            "[timing] find_duplicates: {} duplicate groups found",
            groups.len()
        );

        time_end!(t_dup, "find_duplicates: total");
        Ok(groups)
    })
    .await
    .map_err(|e| e.to_string())?
}

/// Removes duplicate images from the database and optionally from the filesystem based on the specified mode.
///
/// # Arguments
/// * `mode` - A string indicating the mode of operation. If set to "system", duplicate files will also be removed from the filesystem.
/// * `app` - A handle to the Tauri application, used to access the application state.
///
/// # Returns
/// * `Result<usize, String>` - A result containing the number of duplicate images removed, or an error message if the operation fails.
#[tauri::command]
pub async fn remove_duplicates(mode: String, app: AppHandle) -> Result<usize, String> {
    tokio::task::spawn_blocking(move || -> Result<usize, String> {
        let state = app.state::<AppState>();

        time_start!(t_dedup);

        // Read the embeddings in their own scope, so the connection lock is released
        // before the delete calls below take it again.
        let images = {
            let conn = state.conn.lock().map_err(|e| e.to_string())?;
            time_block!(
                "remove_duplicates: load embeddings",
                load_embeddings(&conn).map_err(|e| e.to_string())?
            )
        };

        let to_remove = time_block!(
            "remove_duplicates: pairwise comparison",
            paths_to_remove(&images)
        );
        eprintln!(
            "[timing] remove_duplicates: {} duplicates to remove",
            to_remove.len()
        );

        time_block!("remove_duplicates: DB delete", {
            for path in &to_remove {
                let _ = db::delete_image_path(&state, path.clone());
                if mode == "system" {
                    std::fs::remove_file(path).ok();
                }
            }
        });

        time_end!(t_dedup, "remove_duplicates: total");
        let _ = app.emit("index-complete", ());
        Ok(to_remove.len())
    })
    .await
    .map_err(|e| e.to_string())?
}
