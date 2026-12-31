//! This module contains search commands

use crate::models::state::AppState;
use crate::search;
use crate::state::NO_MODEL;
use tauri::State;

/// Searches the indexed images for a text query.
///
/// Returns an error if no model is loaded yet.
#[tauri::command]
pub fn search(query: String, state: State<AppState>) -> Result<Vec<(String, f32, f32)>, String> {
    let mut session_guard = state.text_session.lock().map_err(|e| e.to_string())?;
    let Some(session) = session_guard.as_mut() else {
        return Err(NO_MODEL.to_string());
    };

    let tokenizer_guard = state.tokenizer.lock().map_err(|e| e.to_string())?;
    let Some(tokenizer) = tokenizer_guard.as_ref() else {
        return Err(NO_MODEL.to_string());
    };

    Ok(search::query::search(&query, tokenizer, session, &state))
}
