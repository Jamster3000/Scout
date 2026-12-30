//! This module contains search commands

use crate::models::state::AppState;
use crate::search;
use crate::state::NO_MODEL;
use tauri::State;

/// This command searches for a query in the database and returns the results
///
/// # Arguments
/// * `query` - The query to search for
/// * `state` - The application state
///
/// # Returns
/// A vector of tuples containing the search results, where each tuple contains the document ID, the score, and the rank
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

    let conn = state.conn.lock().map_err(|e| e.to_string())?;
    Ok(search::query::search(&query, tokenizer, session, &conn))
}
