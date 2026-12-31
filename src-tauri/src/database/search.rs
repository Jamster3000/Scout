use super::common::lock_connection;
use super::settings::get_settings_model_family;
use crate::models::state::AppState;
use crate::settings_sync::default_value;
use rusqlite::{Row, params};
use std::collections::HashMap;

pub type Candidate = (String, Vec<u8>, f32);

const CANDIDATES_SQL: &str = "SELECT i.path, e.embedding, COALESCE(i.aspect_ratio, 1.0)
     FROM images i
     INNER JOIN embeddings e ON e.image_id = i.id AND e.model_family = ?1";

const CANDIDATES_EXCLUDING_SQL: &str = "SELECT i.path, e.embedding, COALESCE(i.aspect_ratio, 1.0)
     FROM images i
     INNER JOIN embeddings e ON e.image_id = i.id AND e.model_family = ?1
     WHERE i.path != ?2";

const SOURCE_EMBEDDING_SQL: &str = "SELECT e.embedding
     FROM images i
     INNER JOIN embeddings e ON e.image_id = i.id AND e.model_family = ?2
     WHERE i.path = ?1";

const FEEDBACK_SQL: &str = "SELECT path, signal FROM feedback WHERE query = ?1";

pub fn active_model_family(state: &AppState) -> String {
    get_settings_model_family(state).unwrap_or_else(|_| {
        default_value("model_family")
            .unwrap_or("CLIP ViT-B-16")
            .to_string()
    })
}

fn read_candidate(row: &Row) -> rusqlite::Result<Candidate> {
    Ok((
        row.get(0)?,
        row.get(1)?,
        row.get::<_, f32>(2).unwrap_or(1.0),
    ))
}

pub fn get_candidates(state: &AppState, model_family: &str) -> Result<Vec<Candidate>, String> {
    let conn = lock_connection(state)?;

    let mut stmt = conn
        .prepare_cached(CANDIDATES_SQL)
        .map_err(|e| e.to_string())?;
    let rows = stmt
        .query_map(params![model_family], read_candidate)
        .map_err(|e| e.to_string())?;

    Ok(rows.filter_map(Result::ok).collect())
}

pub fn get_candidates_excluding(
    state: &AppState,
    model_family: &str,
    exclude_path: &str,
) -> Result<Vec<Candidate>, String> {
    let conn = lock_connection(state)?;

    let mut stmt = conn
        .prepare_cached(CANDIDATES_EXCLUDING_SQL)
        .map_err(|e| e.to_string())?;
    let rows = stmt
        .query_map(params![model_family, exclude_path], read_candidate)
        .map_err(|e| e.to_string())?;

    Ok(rows.filter_map(Result::ok).collect())
}

pub fn get_source_embedding(
    state: &AppState,
    path: &str,
    model_family: &str,
) -> Result<Option<Vec<u8>>, String> {
    let conn = lock_connection(state)?;

    match conn.query_row(SOURCE_EMBEDDING_SQL, params![path, model_family], |r| {
        r.get::<_, Vec<u8>>(0)
    }) {
        Ok(bytes) => Ok(Some(bytes)),
        Err(rusqlite::Error::QueryReturnedNoRows) => Ok(None),
        Err(e) => Err(e.to_string()),
    }
}

pub fn get_feedback(state: &AppState, query: &str) -> Result<HashMap<String, i32>, String> {
    let conn = lock_connection(state)?;

    let mut stmt = conn
        .prepare_cached(FEEDBACK_SQL)
        .map_err(|e| e.to_string())?;
    let rows = stmt
        .query_map(params![query], |row| {
            Ok((row.get::<_, String>(0)?, row.get::<_, i32>(1)?))
        })
        .map_err(|e| e.to_string())?;

    Ok(rows.filter_map(Result::ok).collect())
}
