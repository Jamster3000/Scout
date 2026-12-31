use super::common::lock_connection;
use crate::models::state::AppState;

pub type ThumbnailRow = (String, Vec<u8>, Option<Vec<u8>>);

pub type ThumbnailUpdate = (String, Vec<u8>);

pub fn get_thumbnail_rows(state: &AppState, paths: &[String]) -> Result<Vec<ThumbnailRow>, String> {
    let conn = lock_connection(state)?;
    Ok(crate::search::thumbnails::get_thumbnails(paths, &conn))
}

pub fn save_thumbnails(state: &AppState, thumbs: &[ThumbnailUpdate]) -> Result<(), String> {
    let conn = lock_connection(state)?;

    for (path, bytes) in thumbs {
        conn.execute(
            "UPDATE images SET thumbnail = ?1 WHERE path = ?2",
            rusqlite::params![bytes, path],
        )
        .ok();
    }

    Ok(())
}
