use super::common::lock_connection;
use crate::models::state::AppState;
use rusqlite::Connection;

pub fn folder_like_patterns(path: &str) -> (String, String) {
    (
        format!("{}%", path.replace('\\', "/")),
        format!("{}%", path),
    )
}

pub fn delete_image_path(state: &AppState, path: String) -> Result<(), String> {
    let conn = lock_connection(state)?;

    conn.execute(
        "DELETE FROM images WHERE path = ?1",
        rusqlite::params![path],
    )
    .map_err(|e: rusqlite::Error| e.to_string())?;

    Ok(())
}

pub fn get_folder_image_paths(state: &AppState, path: &str) -> Result<Vec<String>, String> {
    let conn = lock_connection(state)?;
    let (pattern, pattern_win) = folder_like_patterns(path);

    let mut stmt = conn
        .prepare("SELECT path FROM images WHERE path LIKE ?1 OR path LIKE ?2")
        .map_err(|e| e.to_string())?;

    let paths: Vec<String> = stmt
        .query_map(rusqlite::params![pattern, pattern_win], |r| r.get(0))
        .map_err(|e| e.to_string())?
        .filter_map(|r| r.ok())
        .collect();

    Ok(paths)
}

pub fn get_all_image_paths(state: &AppState) -> Result<Vec<String>, String> {
    let conn = lock_connection(state)?;

    let mut stmt = conn
        .prepare("SELECT path FROM images")
        .map_err(|e| e.to_string())?;

    let paths: Vec<String> = stmt
        .query_map([], |r| r.get(0))
        .map_err(|e| e.to_string())?
        .filter_map(|r| r.ok())
        .collect();

    Ok(paths)
}

pub fn delete_folder_images(state: &AppState, path: &str) -> Result<(), String> {
    let conn = lock_connection(state)?;
    let (pattern, pattern_win) = folder_like_patterns(path);

    conn.execute(
        "DELETE FROM images WHERE path LIKE ?1 OR path LIKE ?2",
        rusqlite::params![pattern, pattern_win],
    )
    .map_err(|e| e.to_string())?;

    Ok(())
}

pub fn fresh_database(state: &AppState) -> Result<(), String> {
    let conn = lock_connection(state)?;

    conn.execute_batch(
        "
            PRAGMA foreign_keys = OFF;
            BEGIN TRANSACTION;
            DELETE FROM collection_items;
            DELETE FROM embeddings;
            DELETE FROM images;
            DELETE FROM feedback;
            DELETE FROM watched_folders;
            COMMIT;
            PRAGMA foreign_keys = ON;
        ",
    )
    .map_err(|e| e.to_string())?;

    let _ = conn.execute("VACUUM;", []);

    Ok(())
}

pub fn count_folder_images(conn: &Connection, path: &str) -> i64 {
    let (pattern, pattern_win) = folder_like_patterns(path);

    conn.query_row(
        "SELECT COUNT(*) FROM images WHERE path LIKE ?1 OR path LIKE ?2",
        rusqlite::params![pattern, pattern_win],
        |r| r.get(0),
    )
    .unwrap_or(0)
}
