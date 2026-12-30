//! This module includes all rust commands related to collections

use crate::models::collections::{Collection, CollectionItem};
use crate::models::state::AppState;
use tauri::State;

/// Creates a new collection
///
/// # Arguments
/// * `name` - The name of the collection
/// * `description` - An optional description of the collection
/// * `state` - The application state containing the database connection
///
/// # Returns
/// * `Result<i32, String>` - Returns the ID of the newly created collection on success, or an error message on failure
#[tauri::command]
pub fn create_collection(
    name: String,
    description: Option<String>,
    state: State<AppState>,
) -> Result<i32, String> {
    let conn = state.conn.lock().map_err(|e| e.to_string())?;

    conn.execute(
        "INSERT INTO collections (name, description) VALUES (?1, ?2)",
        rusqlite::params![name, description],
    )
    .map_err(|e| e.to_string())?;

    let collection_id: i32 = conn
        .query_row("SELECT last_insert_rowid()", [], |r| r.get(0))
        .map_err(|e| e.to_string())?;

    Ok(collection_id)
}

/// Retrieves all collections from the database
///
/// # Arguments
/// * `state` - The application state containing the database connection
///
/// # Returns
/// * `Result<Vec<Collection>, String>` - Returns a vector of collections on success, or an error message on failure
#[tauri::command]
pub fn get_collections(state: State<AppState>) -> Result<Vec<Collection>, String> {
    let conn = state.conn.lock().map_err(|e| e.to_string())?;

    let mut stmt = conn.prepare(
        "SELECT id, name, description, created_at, updated_at FROM collections ORDER BY updated_at DESC"
    ).map_err(|e| e.to_string())?;

    let collections = stmt
        .query_map([], |row| {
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

/// Updates the name of a collection
///
/// # Arguments
/// * `collection_id` - The ID of the collection to update
/// * `new_name` - The new name for the collection
/// * `state` - The application state containing the database connection
///
/// # Returns
/// * `Result<(), String>` - Returns Ok on success, or an error message on failure
#[tauri::command]
pub fn rename_collection(
    collection_id: i32,
    new_name: String,
    state: State<AppState>,
) -> Result<(), String> {
    let conn = state.conn.lock().map_err(|e| e.to_string())?;

    conn.execute(
        "UPDATE collections SET name = ?1, updated_at = unixepoch() WHERE id = ?2",
        rusqlite::params![new_name, collection_id],
    )
    .map_err(|e| e.to_string())?;

    Ok(())
}

/// Deletes a collection and its associated items
///
/// # Arguments
/// * `collection_id` - The ID of the collection to delete
/// * `state` - The application state containing the database connection
///
/// # Returns
/// * `Result<(), String>` - Returns Ok on success, or an error message on failure
#[tauri::command]
pub fn delete_collection(collection_id: i32, state: State<AppState>) -> Result<(), String> {
    let conn = state.conn.lock().map_err(|e| e.to_string())?;

    conn.execute(
        "DELETE FROM collections WHERE id = ?1",
        rusqlite::params![collection_id],
    )
    .map_err(|e| e.to_string())?;

    Ok(())
}

/// Adds an image to a collection
///
/// # Arguments
/// * `collection_id` - The ID of the collection to add the image to
/// * `image_path` - The path of the image to add
/// * `state` - The application state containing the database connection
///
/// # Returns
/// * `Result<(), String>` - Returns Ok on success, or an error message on failure
#[tauri::command]
pub fn add_to_collection(
    collection_id: i32,
    image_path: String,
    state: State<AppState>,
) -> Result<(), String> {
    let conn = state.conn.lock().map_err(|e| e.to_string())?;

    // Get the image_id from the path
    let image_id: i32 = conn
        .query_row(
            "SELECT id FROM images WHERE path = ?1",
            rusqlite::params![image_path],
            |r| r.get(0),
        )
        .map_err(|e| e.to_string())?;

    // Insert into collection_items
    conn.execute(
        "INSERT INTO collection_items (collection_id, image_id) VALUES (?1, ?2)",
        rusqlite::params![collection_id, image_id],
    )
    .map_err(|e| e.to_string())?;

    Ok(())
}

/// Removes an image from a collection
///
/// # Arguments
/// * `collection_id` - The ID of the collection to remove the image from
/// * `image_path` - The path of the image to remove
/// * `state` - The application state containing the database connection
///
/// # Returns
/// * `Result<(), String>` - Returns Ok on success, or an error message on failure
#[tauri::command]
pub fn remove_from_collection(
    collection_id: i32,
    image_path: String,
    state: State<AppState>,
) -> Result<(), String> {
    let conn = state.conn.lock().map_err(|e| e.to_string())?;

    // Get the image_id from the path
    let image_id: i32 = conn
        .query_row(
            "SELECT id FROM images WHERE path = ?1",
            rusqlite::params![image_path],
            |r| r.get(0),
        )
        .map_err(|e| e.to_string())?;

    // Delete from collection_items
    conn.execute(
        "DELETE FROM collection_items WHERE collection_id = ?1 AND image_id = ?2",
        rusqlite::params![collection_id, image_id],
    )
    .map_err(|e| e.to_string())?;

    Ok(())
}

/// Retrieves all items in a collection
///
/// # Arguments
/// * `collection_id` - The ID of the collection to retrieve items from
/// * `state` - The application state containing the database connection
///
/// # Returns
/// * `Result<Vec<CollectionItem>, String>` - Returns a vector of collection items on success, or an error message on failure
#[tauri::command]
pub fn get_collection_items(
    collection_id: i32,
    state: State<AppState>,
) -> Result<Vec<CollectionItem>, String> {
    let conn = state.conn.lock().map_err(|e| e.to_string())?;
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

/// Checks if an image is in a collection
///
/// # Arguments
/// * `collection_id` - The ID of the collection to check
/// * `image_path` - The path of the image to check
/// * `state` - The application state containing the database connection
///
/// # Returns
/// * `Result<bool, String>` - Returns true if the image is in the collection, false otherwise, or an error message on failure
#[tauri::command]
pub fn is_image_in_collection(
    collection_id: i32,
    image_path: String,
    state: State<AppState>,
) -> Result<bool, String> {
    let conn = state.conn.lock().map_err(|e| e.to_string())?;

    let image_id: i32 = conn
        .query_row(
            "SELECT id FROM images WHERE path = ?1",
            rusqlite::params![image_path],
            |r| r.get(0),
        )
        .map_err(|e| e.to_string())?;

    let count: i64 = conn
        .query_row(
            "SELECT COUNT(*) FROM collection_items WHERE collection_id = ?1 AND image_id = ?2",
            rusqlite::params![collection_id, image_id],
            |r| r.get(0),
        )
        .map_err(|e| e.to_string())?;

    Ok(count > 0)
}

/// Retrieves all collections that an image belongs to
///
/// # Arguments
/// * `image_path` - The path of the image to check
/// * `state` - The application state containing the database connection
///
/// # Returns
/// * `Result<Vec<Collection>, String>` - Returns a vector of collections that the image belongs to on success, or an error message on failure
#[tauri::command]
pub fn get_image_collections(
    image_path: String,
    state: State<AppState>,
) -> Result<Vec<Collection>, String> {
    let conn = state.conn.lock().map_err(|e| e.to_string())?;

    let image_id: i32 = conn
        .query_row(
            "SELECT id FROM images WHERE path = ?1",
            rusqlite::params![image_path],
            |r| r.get(0),
        )
        .map_err(|e| e.to_string())?;

    let mut stmt = conn
        .prepare(
            "SELECT c.id, c.name, c.description, c.created_at, c.updated_at
         FROM collections c
         JOIN collection_items ci ON c.id = ci.collection_id
         WHERE ci.image_id = ?1
         ORDER BY c.updated_at DESC",
        )
        .map_err(|e| e.to_string())?;

    let collections = stmt
        .query_map(rusqlite::params![image_id], |row| {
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

/// Retrieves the count of items in a collection
///
/// # Arguments
/// * `collection_id` - The ID of the collection to count items for
/// * `state` - The application state containing the database connection
///
/// # Returns
/// * `Result<i64, String>` - Returns the count of items in the collection on success, or an error message on failure
#[tauri::command]
pub fn get_collection_count(collection_id: i32, state: State<AppState>) -> Result<i64, String> {
    let conn = state.conn.lock().map_err(|e| e.to_string())?;
    let count: i64 = conn
        .query_row(
            "SELECT COUNT(*) FROM collection_items WHERE collection_id = ?1",
            rusqlite::params![collection_id],
            |r| r.get(0),
        )
        .map_err(|e| e.to_string())?;
    Ok(count)
}
