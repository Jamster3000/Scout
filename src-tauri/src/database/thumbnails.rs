use super::common::lock_connection;
use crate::models::state::AppState;
use rusqlite::params_from_iter;
use std::collections::HashMap;

pub type ThumbnailRow = (String, Vec<u8>, Option<Vec<u8>>);

pub type ThumbnailUpdate = (String, Vec<u8>);

pub fn get_thumbnail_rows(state: &AppState, paths: &[String]) -> Result<Vec<ThumbnailRow>, String> {
    if paths.is_empty() {
        return Ok(vec![]);
    }

    let conn = lock_connection(state)?;

    let placeholders = vec!["?"; paths.len()].join(", ");
    let sql =
        format!("SELECT path, thumbnail, raw_preview FROM images WHERE path IN ({placeholders})");

    let mut stmt = conn.prepare(&sql).map_err(|e| e.to_string())?;
    let rows = stmt
        .query_map(params_from_iter(paths.iter()), |row| {
            Ok((
                row.get::<_, String>(0)?,
                row.get::<_, Vec<u8>>(1).unwrap_or_default(),
                row.get::<_, Option<Vec<u8>>>(2).ok().flatten(),
            ))
        })
        .map_err(|e| e.to_string())?;

    let mut by_path: HashMap<String, (Vec<u8>, Option<Vec<u8>>)> = rows
        .filter_map(Result::ok)
        .map(|(path, thumb, raw)| (path, (thumb, raw)))
        .collect();

    Ok(paths
        .iter()
        .filter_map(|p| {
            by_path
                .remove(p)
                .map(|(thumb, raw)| (p.clone(), thumb, raw))
        })
        .collect())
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
