use crate::models::state::AppState;
use rusqlite::Connection;
use std::sync::MutexGuard;

pub fn lock_connection(state: &AppState) -> Result<MutexGuard<'_, Connection>, String> {
    state.conn.lock().map_err(|e| e.to_string())
}

pub fn get_image_id(conn: &Connection, image: String) -> Result<i32, String> {
    let image_id: i32 = conn
        .query_row(
            "SELECT id FROM images WHERE path = ?1",
            rusqlite::params![image],
            |r| r.get(0),
        )
        .map_err(|e| e.to_string())?;

    Ok(image_id)
}
