use super::common::lock_connection;
use crate::models::state::AppState;
use std::collections::HashMap;

pub fn get_settings_model_family(state: &AppState) -> Result<String, String> {
    let conn = lock_connection(state)?;

    conn.query_row(
        "SELECT value FROM settings WHERE key = 'model_family'",
        [],
        |row| row.get(0),
    )
    .map_err(|e| e.to_string())
}

pub fn get_all_settings(state: &AppState) -> Result<HashMap<String, String>, String> {
    let conn = lock_connection(state)?;

    let mut stmt = conn
        .prepare("SELECT key, value FROM settings")
        .map_err(|e| e.to_string())?;

    let map = stmt
        .query_map([], |row| {
            Ok((row.get::<_, String>(0)?, row.get::<_, String>(1)?))
        })
        .map_err(|e| e.to_string())?
        .filter_map(|r| r.ok())
        .collect::<HashMap<_, _>>();

    Ok(map)
}

pub fn upsert_setting(state: &AppState, key: &str, value: &str) -> Result<(), String> {
    let conn = lock_connection(state)?;

    conn.execute(
        "INSERT INTO settings (key, value) VALUES (?1, ?2)
         ON CONFLICT(key) DO UPDATE SET value = ?2",
        rusqlite::params![key, value],
    )
    .map_err(|e| e.to_string())?;

    Ok(())
}
