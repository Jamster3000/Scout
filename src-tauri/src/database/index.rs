use super::common::lock_connection;
use super::db::{count_folder_images, delete_folder_images};
use super::watch_folders::delete_watched_folder;
use crate::models::state::AppState;

pub fn read_thumbnail_size(state: &AppState) -> u32 {
    let Ok(conn) = lock_connection(state) else {
        return 224;
    };

    conn.query_row(
        "SELECT value FROM settings WHERE key = 'thumbnail_size'",
        [],
        |r| r.get::<_, String>(0),
    )
    .ok()
    .and_then(|v| v.parse().ok())
    .unwrap_or(224)
}

pub fn is_image_indexed(state: &AppState, path: &str) -> bool {
    let Ok(conn) = lock_connection(state) else {
        return false;
    };

    conn.query_row(
        "SELECT COUNT(*) FROM images WHERE path = ?1",
        rusqlite::params![path],
        |r| r.get::<_, i64>(0),
    )
    .unwrap_or(0)
        > 0
}

pub fn get_indexed_count(state: &AppState) -> Result<i64, String> {
    let conn = lock_connection(state)?;

    let model_family = conn
        .query_row(
            "SELECT value FROM settings WHERE key = 'model_family'",
            [],
            |r| r.get::<_, String>(0),
        )
        .unwrap_or_else(|_| "CLIP ViT-B-16".to_string());

    conn.query_row(
        "SELECT COUNT(*) FROM embeddings WHERE model_family = ?1",
        rusqlite::params![model_family],
        |r| r.get(0),
    )
    .map_err(|e| e.to_string())
}

pub fn unindex_folder(state: &AppState, path: &str) -> Result<i64, String> {
    let deleted = {
        let conn = lock_connection(state)?;
        count_folder_images(&conn, path)
    };

    delete_folder_images(state, path)?;
    delete_watched_folder(state, path)?;

    Ok(deleted)
}
