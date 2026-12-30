use super::common::lock_connection;
use crate::models::collections::{Collection, CollectionItem};
use crate::models::state::AppState;
use rusqlite::Connection;

fn get_image_id(conn: &Connection, image: String) -> Result<i32, String> {
    let image_id: i32 = conn
        .query_row(
            "SELECT id FROM images WHERE path = ?1",
            rusqlite::params![image],
            |r| r.get(0),
        )
        .map_err(|e| e.to_string())?;

    Ok(image_id)
}

pub fn get_collections(
    stmt: &mut rusqlite::Statement,
    params: &[&dyn rusqlite::ToSql],
) -> Result<Vec<Collection>, String> {
    let collections = stmt
        .query_map(params, |row| {
            Ok(Collection {
                id: row.get(0)?,
                name: row.get(1)?,
                description: row.get(2)?,
                created_at: row.get(3)?,
                updated_at: row.get(4)?,
            })
        })
        .map_err(|e| e.to_string())?
        .filter_map(|r| r.ok())
        .collect();

    Ok(collections)
}

pub fn create_collection(
    state: &AppState,
    name: String,
    description: Option<String>,
) -> Result<i32, String> {
    let conn = lock_connection(state)?;

    conn.execute(
        "INSERT INTO collections (name, description) VALUES (?1, ?2)",
        rusqlite::params![name, description],
    )
    .map_err(|e| e.to_string())?;

    Ok(conn.last_insert_rowid() as i32)
}

pub fn get_all_collections(state: &AppState) -> Result<Vec<Collection>, String> {
    let conn = lock_connection(state)?;

    let mut stmt = conn.prepare(
        "SELECT id, name, description, created_at, updated_at FROM collections ORDER BY updated_at DESC"
    ).map_err(|e| e.to_string())?;

    let collections = get_collections(&mut stmt, &[])?;

    Ok(collections)
}

pub fn update_collection(
    state: &AppState,
    collection_id: i32,
    name: String,
    description: Option<String>,
) -> Result<(), String> {
    let conn = lock_connection(state)?;

    conn.execute(
        "UPDATE collections SET name = ?1, description = ?2, updated_at = unixepoch() WHERE id = ?3",
        rusqlite::params![name, description, collection_id],
    )
        .map_err(|e| e.to_string())?;

    Ok(())
}

pub fn delete_collection(state: &AppState, collection_id: i32) -> Result<(), String> {
    let conn = lock_connection(state)?;

    conn.execute(
        "DELETE FROM collections WHERE id = ?1",
        rusqlite::params![collection_id],
    )
    .map_err(|e| e.to_string())?;

    Ok(())
}

pub fn add_file_to_collection(
    state: &AppState,
    file: String,
    collection_id: i32,
) -> Result<(), String> {
    let conn = lock_connection(state)?;

    let image_id: i32 = get_image_id(&conn, file)?;

    conn.execute(
        "INSERT INTO collection_items (collection_id, image_id) VALUES (?1, ?2)",
        rusqlite::params![collection_id, image_id],
    )
    .map_err(|e| e.to_string())?;

    Ok(())
}

pub fn remove_file_from_collection(
    state: &AppState,
    file: String,
    collection_id: i32,
) -> Result<(), String> {
    let conn = lock_connection(state)?;

    let image_id: i32 = get_image_id(&conn, file)?;

    conn.execute(
        "DELETE FROM collection_items WHERE collection_id = ?1 AND image_id = ?2",
        rusqlite::params![collection_id, image_id],
    )
    .map_err(|e| e.to_string())?;

    Ok(())
}

pub fn get_all_collection_items(
    state: &AppState,
    collection_id: i32,
) -> Result<Vec<CollectionItem>, String> {
    let conn = lock_connection(state)?;

    let mut stmt = conn
        .prepare(
            "SELECT ci.id, ci.collection_id, i.path, i.thumbnail, i.aspect_ratio, ci.added_at
         FROM collection_items ci
         JOIN images i ON ci.image_id = i.id
         WHERE ci.collection_id = ?1
         ORDER BY ci.added_at DESC",
        )
        .map_err(|e| e.to_string())?;

    let items = stmt
        .query_map(rusqlite::params![collection_id], |row| {
            Ok(CollectionItem {
                id: row.get(0)?,
                collection_id: row.get(1)?,
                path: row.get(2)?,
                thumbnail: row.get(3)?,
                aspect_ratio: row.get(4)?,
                added_at: row.get(5)?,
            })
        })
        .map_err(|e| e.to_string())?
        .filter_map(|r| r.ok())
        .collect();

    Ok(items)
}

pub fn is_image_in_collection(
    state: &AppState,
    collection_id: i32,
    image_path: String,
) -> Result<bool, String> {
    let conn = lock_connection(state)?;

    let image_id: i32 = get_image_id(&conn, image_path)?;

    let count: i64 = conn
        .query_row(
            "SELECT COUNT(*) FROM collection_items WHERE collection_id = ?1 AND image_id = ?2",
            rusqlite::params![collection_id, image_id],
            |r| r.get(0),
        )
        .map_err(|e| e.to_string())?;

    Ok(count > 0)
}

pub fn get_all_images_collections(
    state: &AppState,
    image_path: String,
) -> Result<Vec<Collection>, String> {
    let conn = lock_connection(state)?;

    let image_id: i32 = get_image_id(&conn, image_path)?;

    let mut stmt = conn
        .prepare(
            "SELECT c.id, c.name, c.description, c.created_at, c.updated_at
         FROM collections c
         JOIN collection_items ci ON c.id = ci.collection_id
         WHERE ci.image_id = ?1
         ORDER BY c.updated_at DESC",
        )
        .map_err(|e| e.to_string())?;

    let collections = get_collections(&mut stmt, &[&image_id as &dyn rusqlite::ToSql])?;

    Ok(collections)
}

pub fn get_collection_quantity(state: &AppState, collection_id: i32) -> Result<i64, String> {
    let conn = lock_connection(state)?;

    let count: i64 = conn
        .query_row(
            "SELECT COUNT(*) FROM collection_items WHERE collection_id = ?1",
            rusqlite::params![collection_id],
            |r| r.get(0),
        )
        .map_err(|e| e.to_string())?;

    Ok(count)
}
