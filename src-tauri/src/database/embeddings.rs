use super::common::{get_image_id, lock_connection};
use crate::models::state::AppState;
use rusqlite::params;
use std::collections::HashSet;

pub struct IndexedImage {
    pub path: String,
    pub thumbnail: Vec<u8>,
    pub aspect_ratio: f32,
    pub raw_preview: Option<Vec<u8>>,
    pub embedding: Vec<u8>,
}

pub fn get_settings_embeddings(state: &AppState, model_family: String) -> Result<i32, String> {
    let conn = lock_connection(state)?;

    conn.query_row(
        "SELECT COUNT(*) FROM embeddings WHERE model_family = ?1",
        params![model_family],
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
        params![image_id, model_family, embedding],
    )
    .map_err(|e| e.to_string())?;

    Ok(())
}

pub fn get_embedded_paths(state: &AppState, model_family: &str) -> Result<HashSet<String>, String> {
    let conn = lock_connection(state)?;

    let mut stmt = conn
        .prepare_cached(
            "SELECT i.path FROM images i
             INNER JOIN embeddings e ON e.image_id = i.id AND e.model_family = ?1",
        )
        .map_err(|e| e.to_string())?;

    let paths: HashSet<String> = stmt
        .query_map(params![model_family], |r| r.get::<_, String>(0))
        .map_err(|e| e.to_string())?
        .filter_map(|r| r.ok())
        .collect();

    Ok(paths)
}

pub fn save_indexed_batch(
    state: &AppState,
    model_family: &str,
    images: &[IndexedImage],
) -> Result<(), String> {
    let mut conn = lock_connection(state)?;
    let tx = conn.transaction().map_err(|e| e.to_string())?;

    {
        // OR IGNORE keeps an image indexed by another model, and the embedding insert reuses its id.
        let mut stmt_image = tx
            .prepare_cached(
                "INSERT OR IGNORE INTO images (path, thumbnail, aspect_ratio, raw_preview)
                 VALUES (?1, ?2, ?3, ?4)",
            )
            .map_err(|e| e.to_string())?;

        let mut stmt_embedding = tx
            .prepare_cached(
                "INSERT OR REPLACE INTO embeddings (image_id, model_family, embedding)
                 VALUES ((SELECT id FROM images WHERE path = ?1), ?2, ?3)",
            )
            .map_err(|e| e.to_string())?;

        for image in images {
            stmt_image
                .execute(params![
                    image.path,
                    image.thumbnail,
                    image.aspect_ratio,
                    image.raw_preview
                ])
                .ok();
            stmt_embedding
                .execute(params![image.path, model_family, image.embedding])
                .ok();
        }
    }

    tx.commit().map_err(|e| e.to_string())
}
