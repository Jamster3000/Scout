use super::common::lock_connection;
use crate::models::state::AppState;
use crate::settings_sync;
use rusqlite::{Transaction, params};
use std::collections::{HashMap, HashSet};

pub fn get_settings_model_family(state: &AppState) -> Result<String, String> {
    let conn = lock_connection(state)?;

    conn.query_row(
        "SELECT value FROM settings WHERE key = 'model_family'",
        [],
        |row| row.get(0),
    )
    .map_err(|e| e.to_string())
}

pub fn get_setting(state: &AppState, key: &str) -> String {
    let fallback = || settings_sync::default_value(key).unwrap_or("").to_string();

    let Ok(conn) = lock_connection(state) else {
        return fallback();
    };

    conn.query_row("SELECT value FROM settings WHERE key = ?1", [key], |row| {
        row.get::<_, String>(0)
    })
    .unwrap_or_else(|_| fallback())
}

pub fn get_excluded_file_types(state: &AppState) -> Vec<String> {
    get_setting(state, "excluded_file_types")
        .split(',')
        .filter(|s| !s.trim().is_empty())
        .map(|s| s.trim().to_lowercase())
        .collect()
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
        params![key, value],
    )
    .map_err(|e| e.to_string())?;

    Ok(())
}

/// Reads every (key, value) pair from a two-column query into a map.
fn read_string_map(tx: &Transaction, sql: &str) -> Result<HashMap<String, String>, String> {
    tx.prepare(sql)
        .and_then(|mut stmt| {
            stmt.query_map([], |r| Ok((r.get(0)?, r.get(1)?)))?
                .collect::<Result<_, _>>()
        })
        .map_err(|e| e.to_string())
}

/// Brings the `settings` table in line with settings.json at startup.
///
/// New keys get their default. A key whose default changed in the JSON moves to the new default,
/// but only if the user never changed it. Keys removed from the JSON are deleted.
pub fn sync_settings(state: &AppState) -> Result<(), String> {
    let defaults: HashMap<String, String> = settings_sync::schema()
        .iter()
        .map(|s| (s.key.clone(), s.default.clone()))
        .collect();
    let json_keys: HashSet<&String> = defaults.keys().collect();

    let mut conn = lock_connection(state)?;
    let tx = conn.transaction().map_err(|e| e.to_string())?;

    let current = read_string_map(&tx, "SELECT key, value FROM settings")?;
    let previous = read_string_map(&tx, "SELECT key, default_value FROM setting_defaults")?;

    // Add new keys, and move unchanged values to a changed default.
    for (key, new_default) in &defaults {
        match (previous.get(key), current.get(key)) {
            // Never seen before. Insert it unless the value already exists.
            (None, None) => {
                tx.execute(
                    "INSERT INTO settings (key, value) VALUES (?1, ?2)",
                    params![key, new_default],
                )
                .map_err(|e| e.to_string())?;
            }
            // Seen before, and the value is still the old default. Take the new default.
            (Some(old_default), Some(value))
                if old_default != new_default && value == old_default =>
            {
                tx.execute(
                    "UPDATE settings SET value = ?2 WHERE key = ?1",
                    params![key, new_default],
                )
                .map_err(|e| e.to_string())?;
            }
            // Otherwise the user has changed it, or the default is unchanged. Keep the value.
            _ => {}
        }

        tx.execute(
            "INSERT INTO setting_defaults (key, default_value) VALUES (?1, ?2)
             ON CONFLICT(key) DO UPDATE SET default_value = ?2",
            params![key, new_default],
        )
        .map_err(|e| e.to_string())?;
    }

    // Remove keys that are no longer in the JSON.
    let removed_from_settings: Vec<&String> =
        current.keys().filter(|k| !json_keys.contains(k)).collect();
    let removed_from_defaults: Vec<&String> =
        previous.keys().filter(|k| !json_keys.contains(k)).collect();

    for key in removed_from_settings {
        tx.execute("DELETE FROM settings WHERE key = ?1", params![key])
            .map_err(|e| e.to_string())?;
    }
    for key in removed_from_defaults {
        tx.execute("DELETE FROM setting_defaults WHERE key = ?1", params![key])
            .map_err(|e| e.to_string())?;
        tx.execute("DELETE FROM settings WHERE key = ?1", params![key])
            .map_err(|e| e.to_string())?;
    }

    tx.commit().map_err(|e| e.to_string())
}
