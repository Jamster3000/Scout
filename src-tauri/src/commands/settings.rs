//! This module contains commands related to application settings.

use crate::settings_sync;
use crate::AppState;
use tauri::State;

/// Retrieves all settings from the database and returns them as a HashMap.
///
/// # Arguments
/// * `state` - The application state containing the database connection.
///
/// # Returns
/// A Result containing a HashMap of settings if successful, or an error message if not.
#[tauri::command]
pub fn get_settings(
    state: State<AppState>,
) -> Result<std::collections::HashMap<String, String>, String> {
    let conn = state.conn.lock().map_err(|e| e.to_string())?;
    let mut stmt = conn
        .prepare("SELECT key, value FROM settings")
        .map_err(|e| e.to_string())?;
    let map = stmt
        .query_map([], |row| {
            Ok((row.get::<_, String>(0)?, row.get::<_, String>(1)?))
        })
        .map_err(|e| e.to_string())?
        .filter_map(|r| r.ok())
        .collect();
    Ok(map)
}

/// Sets a setting in the database. If the key already exists, it updates the value.
///
/// # Arguments
/// * `key` - The key of the setting to set.
/// * `value` - The value of the setting to set.
/// * `state` - The application state containing the database connection.
///
/// # Returns
/// A Result indicating success or failure.
#[tauri::command]
pub fn set_setting(key: String, value: String, state: State<AppState>) -> Result<(), String> {
    settings_sync::validate(&key, &value)?;

    let conn = state.conn.lock().map_err(|e| e.to_string())?;
    conn.execute(
        "INSERT INTO settings (key, value) VALUES (?1, ?2)
         ON CONFLICT(key) DO UPDATE SET value = ?2",
        rusqlite::params![key, value],
    )
    .map_err(|e| e.to_string())?;
    Ok(())
}
