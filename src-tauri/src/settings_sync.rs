//! Settings schema, loaded from settings.json. Pure data: no database access.

use crate::models::settings::{SettingDef, SettingsFile};
use std::sync::OnceLock;

const SETTINGS_JSON: &str = include_str!("../data/settings.json");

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
