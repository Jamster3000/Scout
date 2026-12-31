use super::common::lock_connection;
use super::search::active_model_family;
use crate::duplicate::Embedded;
use crate::models::state::AppState;
use crate::search::vector::bytes_to_embedding;
use rusqlite::params;

pub fn get_embeddings(state: &AppState) -> Result<Vec<Embedded>, String> {
    // Read the model family before taking the connection lock, since it locks the connection itself.
    let model_family = active_model_family(state);
    let conn = lock_connection(state)?;

    let mut stmt = conn
        .prepare(
            "SELECT i.path, e.embedding FROM images i
             INNER JOIN embeddings e ON e.image_id = i.id AND e.model_family = ?1
             ORDER BY i.path",
        )
        .map_err(|e| e.to_string())?;

    let rows = stmt
        .query_map(params![model_family], |row| {
            Ok((row.get::<_, String>(0)?, row.get::<_, Vec<u8>>(1)?))
        })
        .map_err(|e| e.to_string())?;

    Ok(rows
        .filter_map(Result::ok)
        .map(|(path, bytes)| (path, bytes_to_embedding(&bytes)))
        .collect())
}
