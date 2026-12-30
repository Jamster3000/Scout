use crate::models::state::AppState;
use rusqlite::Connection;
use std::sync::MutexGuard;

/// let conn = lock_connection(&state)?;
pub fn lock_connection(state: &AppState) -> Result<MutexGuard<'_, Connection>, String> {
    state.conn.lock().map_err(|e| e.to_string())
}
