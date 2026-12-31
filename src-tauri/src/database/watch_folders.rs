use crate::database::common::lock_connection;
use crate::database::db::{count_folder_images, folder_like_patterns};
use crate::models::folder::FolderInfo;
use crate::models::state::AppState;
use rusqlite::Connection;

pub fn delete_watched_folder(state: &AppState, path: &str) -> Result<(), String> {
    let conn = lock_connection(state)?;

    conn.execute(
        "DELETE FROM watched_folders WHERE path = ?1",
        rusqlite::params![path],
    )
    .map_err(|e| e.to_string())?;

    Ok(())
}

pub fn save_watched_folders(
    state: &AppState,
    path: String,
    auto_index: bool,
) -> Result<(), String> {
    let conn = lock_connection(state)?;

    conn.execute(
        "INSERT INTO watched_folders (path, auto_index) VALUES (?1, ?2)
         ON CONFLICT(path) DO UPDATE SET auto_index = ?2",
        rusqlite::params![path, auto_index as i32],
    )
    .map_err(|e| e.to_string())?;

    Ok(())
}

fn last_folder_image(conn: &Connection, path: &str) -> Option<String> {
    let (pattern, pattern_win) = folder_like_patterns(path);

    conn.query_row(
        "SELECT path FROM images WHERE (path LIKE ?1 OR path LIKE ?2)
         ORDER BY indexed_at DESC LIMIT 1",
        rusqlite::params![pattern, pattern_win],
        |r| r.get(0),
    )
    .ok()
}

pub fn get_folder_stats(state: &AppState) -> Result<Vec<FolderInfo>, String> {
    let conn = lock_connection(state)?;

    let mut stmt = conn
        .prepare("SELECT path, auto_index, last_indexed FROM watched_folders ORDER BY path")
        .map_err(|e| e.to_string())?;

    let folders: Vec<(String, bool, Option<i64>)> = stmt
        .query_map([], |row| {
            Ok((
                row.get::<_, String>(0)?,
                row.get::<_, bool>(1)?,
                row.get::<_, Option<i64>>(2)?,
            ))
        })
        .map_err(|e| e.to_string())?
        .filter_map(|r| r.ok())
        .collect();

    let result = folders
        .into_iter()
        .map(|(path, auto_index, last_indexed)| FolderInfo {
            image_count: count_folder_images(&conn, &path),
            last_image_path: last_folder_image(&conn, &path),
            path,
            auto_index,
            last_indexed,
        })
        .collect();

    Ok(result)
}

pub fn update_watch_folder_status(
    state: &AppState,
    auto_index: bool,
    path: String,
) -> Result<(), String> {
    let conn = lock_connection(state)?;

    conn.execute(
        "UPDATE watched_folders SET auto_index = ?1 WHERE path = ?2",
        rusqlite::params![auto_index as i32, path],
    )
    .map_err(|e| e.to_string())?;

    Ok(())
}

pub fn get_auto_index_folders(state: &AppState) -> Vec<String> {
    let Ok(conn) = lock_connection(state) else {
        return Vec::new();
    };
    let Ok(mut stmt) = conn.prepare("SELECT path FROM watched_folders WHERE auto_index = 1") else {
        return Vec::new();
    };
    let Ok(rows) = stmt.query_map([], |r| r.get::<_, String>(0)) else {
        return Vec::new();
    };

    let folders: Vec<String> = rows.filter_map(Result::ok).collect();
    folders
}

pub fn mark_folder_indexed(state: &AppState, folder: &str) -> Result<(), String> {
    let conn = lock_connection(state)?;

    conn.execute(
        "UPDATE watched_folders SET last_indexed = unixepoch() WHERE path = ?1",
        rusqlite::params![folder],
    )
    .map_err(|e| e.to_string())?;

    Ok(())
}
