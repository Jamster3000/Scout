//! This module contains commands related to application settings.

use crate::database::settings as db_settings;
use crate::models::state::AppState;
use crate::settings_sync;
use std::collections::HashMap;
use tauri::State;

/// Retrieves all settings from the database and returns them as a HashMap.
///
/// # Arguments
/// * `state` - The application state containing the database connection.
///
/// # Returns
/// A Result containing a HashMap of settings if successful, or an error message if not.
#[tauri::command]
pub fn get_settings(state: State<AppState>) -> Result<HashMap<String, String>, String> {
    db_settings::get_all_settings(&state)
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
    db_settings::upsert_setting(&state, &key, &value)
}
