//! This module handles settings
//!
//! Keeps the `settings` table in the database in line with settings.json

use rusqlite::{params, Connection};
use serde::Deserialize;
use std::collections::{HashMap, HashSet};
use std::sync::OnceLock;

const SETTINGS_JSON: &str = include_str!("../data/settings.json");

#[derive(Deserialize)]
struct SettingsFile {
    settings: Vec<SettingDef>,
}

#[derive(Deserialize)]
pub struct SettingDef {
    pub key: String,
    #[serde(rename = "type")]
    pub kind: String,
    pub default: String,
    #[serde(default)]
    pub options: Option<Vec<String>>,
    #[serde(default)]
    pub min: Option<i64>,
    #[serde(default)]
    pub max: Option<i64>,
}

pub fn schema() -> &'static [SettingDef] {
    static SCHEMA: OnceLock<Vec<SettingDef>> = OnceLock::new();
    SCHEMA.get_or_init(|| {
        serde_json::from_str::<SettingsFile>(SETTINGS_JSON)
            .expect("src-tauri/data/settings.json is not valid")
            .settings
    })
}

fn find(key: &str) -> Option<&'static SettingDef> {
    schema().iter().find(|d| d.key == key)
}

pub fn default_value(key: &str) -> Option<&'static str> {
    find(key).map(|d| d.default.as_str())
}

pub fn validate(key: &str, value: &str) -> Result<(), String> {
    let def = find(key).ok_or_else(|| format!("Unknown setting '{key}'"))?;

    match def.kind.as_str() {
        "string" => Ok(()),
        "bool" => match value {
            "0" | "1" => Ok(()),
            _ => Err(format!("'{key}' must be \"0\" or \"1\"")),
        },
        "int" => {
            let n: i64 = value
                .trim()
                .parse()
                .map_err(|_| format!("'{key}' must be a whole number"))?;
            if let Some(min) = def.min {
                if n < min {
                    return Err(format!("'{key}' must be at least {min}"));
                }
            }
            if let Some(max) = def.max {
                if n > max {
                    return Err(format!("'{key}' must be at most {max}"));
                }
            }
            Ok(())
        }
        "enum" => {
            let options = def.options.as_deref().unwrap_or(&[]);
            if options.iter().any(|o| o == value) {
                Ok(())
            } else {
                Err(format!("'{key}' must be one of: {}", options.join(", ")))
            }
        }
        other => Err(format!(
            "Setting '{key}' has unknown type '{other}' in settings.json"
        )),
    }
}

pub fn sync(conn: &mut Connection) -> Result<(), String> {
    let file: SettingsFile = serde_json::from_str(SETTINGS_JSON).map_err(|e| e.to_string())?;
    let defaults: HashMap<String, String> = file
        .settings
        .into_iter()
        .map(|s| (s.key, s.default))
        .collect();
    let json_keys: HashSet<&String> = defaults.keys().collect();

    let tx = conn.transaction().map_err(|e| e.to_string())?;

    let current: HashMap<String, String> = tx
        .prepare("SELECT key, value FROM settings")
        .and_then(|mut stmt| {
            stmt.query_map([], |r| Ok((r.get(0)?, r.get(1)?)))?
                .collect::<Result<_, _>>()
        })
        .map_err(|e| e.to_string())?;

    let previous: HashMap<String, String> = tx
        .prepare("SELECT key, default_value FROM setting_defaults")
        .and_then(|mut stmt| {
            stmt.query_map([], |r| Ok((r.get(0)?, r.get(1)?)))?
                .collect::<Result<_, _>>()
        })
        .map_err(|e| e.to_string())?;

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
