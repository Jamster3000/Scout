use crate::database::common::lock_connection;
use crate::models::state::AppState;

pub fn insert_feedback(
    state: &AppState,
    path: String,
    query: String,
    signal: i32,
) -> Result<(), String> {
    let conn = lock_connection(state)?;

    conn.execute(
        "INSERT INTO feedback (path, query, signal) VALUES (?1, ?2, ?3)
         ON CONFLICT(path, query) DO UPDATE SET signal = ?3",
        rusqlite::params![path, query, signal],
    )
    .map_err(|e| e.to_string())?;

    Ok(())
}
