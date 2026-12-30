//! This module includes all rust commands related to collections

use crate::database::collections;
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
    collections::create_collection(&state, name, description)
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
    collections::get_all_collections(&state)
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
    new_description: Option<String>,
    state: State<AppState>,
) -> Result<(), String> {
    collections::update_collection(&state, collection_id, new_name, new_description)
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
    collections::delete_collection(&state, collection_id)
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
    collections::add_file_to_collection(&state, image_path, collection_id)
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
    collections::remove_file_from_collection(&state, image_path, collection_id)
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
    collections::get_all_collection_items(&state, collection_id)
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
    collections::is_image_in_collection(&state, collection_id, image_path)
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
    collections::get_all_images_collections(&state, image_path)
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
    collections::get_collection_quantity(&state, collection_id)
}
