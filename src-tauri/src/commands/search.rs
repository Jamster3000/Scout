//! This module contains search commands

use crate::search;
use crate::state::AppState;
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
    let mut session = state.text_session.lock().map_err(|e| e.to_string())?;
    let tokenizer = state.tokenizer.lock().map_err(|e| e.to_string())?;
    let conn = state.conn.lock().map_err(|e| e.to_string())?;
    let results = search::search(&query, &tokenizer, &mut session, &conn);

    Ok(results)
}
