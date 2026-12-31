use super::common::{get_image_id, lock_connection};
use crate::models::state::AppState;

pub fn get_settings_embeddings(state: &AppState, model_family: String) -> Result<i32, String> {
    let conn = lock_connection(state)?;

    conn.query_row(
        "SELECT COUNT(*) FROM embeddings WHERE model_family = ?1",
        rusqlite::params![model_family],
        |r| r.get::<_, i32>(0),
    )
    .map_err(|e| e.to_string())
}

pub fn insert_embeddings(
    state: &AppState,
    path: String,
    model_family: String,
    embedding: Vec<u8>,
) -> Result<(), String> {
    let conn = lock_connection(state)?;
    let image_id = get_image_id(&conn, path)?;

    conn.execute(
        "INSERT OR REPLACE INTO embeddings (image_id, model_family, embedding)
         VALUES (?1, ?2, ?3)",
        rusqlite::params![image_id, model_family, embedding],
    )
    .map_err(|e| e.to_string())?;

    Ok(())
}
