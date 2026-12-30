//! This module provides functionality to identify and group duplicate images based on their embeddings.
//!
//! It includes functions to load embeddings from a SQLite database, find groups of duplicates, and determine which image paths should be removed.

use crate::config::DUPLICATE_THRESHOLD;
use crate::search::common::load_model_family;
use crate::search::vector::{bytes_to_embedding, cosine_similarity};
use rusqlite::{Connection, params};
use std::collections::HashSet;

pub type Embedded = (String, Vec<f32>);

/// Loads every image embedding for the active model family, sorted by path.
///
/// # Arguments
/// * `conn` - A reference to the SQLite database connection.
///
/// # Returns
/// * `rusqlite::Result<Vec<Embedded>>` - A vector of tuples containing the image path and its embedding.
///
/// # Example
/// ```
/// let conn = Connection::open("scout.db")?;
/// let embeddings = load_embeddings(&conn)?;
/// ```
pub fn load_embeddings(conn: &Connection) -> rusqlite::Result<Vec<Embedded>> {
    let model_family = load_model_family(conn);
    let mut stmt = conn.prepare(
        "SELECT i.path, e.embedding FROM images i
         INNER JOIN embeddings e ON e.image_id = i.id AND e.model_family = ?1
         ORDER BY i.path",
    )?;
    let rows = stmt.query_map(params![model_family], |row| {
        Ok((row.get::<_, String>(0)?, row.get::<_, Vec<u8>>(1)?))
    })?;
    Ok(rows
        .filter_map(Result::ok)
        .map(|(path, bytes)| (path, bytes_to_embedding(&bytes)))
        .collect())
}

/// Groups images whose embeddings are at or above the duplicate threshold.
/// The first image in each group (by path order) is the leader. Only groups with more than one member are returned.
///
/// # Arguments
/// * `images` - A slice of tuples containing image paths and their embeddings.
///
/// # Returns
/// * `Vec<Vec<String>>` - A vector of vectors, where each inner vector contains the paths of images that are duplicates of each other.
///
/// # Example
/// ```
/// let images: Vec<Embedded> = vec![
///	   ("image1.jpg".to_string(), vec![0.1, 0.2, 0.3]),
///	   ("image2.jpg".to_string(), vec![0.1, 0.2, 0.3]),
///    ("image3.jpg".to_string(), vec![0.4, 0.5, 0.6]),
/// ];
/// let groups = find_groups(&images);
/// ```
pub fn find_groups(images: &[Embedded]) -> Vec<Vec<String>> {
    let mut grouped: HashSet<usize> = HashSet::new();
    let mut groups = Vec::new();

    for i in 0..images.len() {
        if grouped.contains(&i) {
            continue;
        }
        let mut group = vec![images[i].0.clone()];

        for j in (i + 1)..images.len() {
            if grouped.contains(&j) {
                continue;
            }
            if cosine_similarity(&images[i].1, &images[j].1) >= DUPLICATE_THRESHOLD {
                group.push(images[j].0.clone());
                grouped.insert(j);
            }
        }

        if group.len() > 1 {
            grouped.insert(i);
            groups.push(group);
        }
    }
    groups
}

/// Returns the paths that should be removed: every member of each group except its leader.
///
/// # Arguments
/// * `images` - A slice of tuples containing image paths and their embeddings.
///
/// # Returns
/// * `Vec<String>` - A vector of image paths that are considered duplicates and should be removed.
///
/// # Example
/// ```
/// let images: Vec<Embedded> = vec![
///  ("image1.jpg".to_string(), vec![0.1, 0.2, 0.3]),
///  ("image2.jpg".to_string(), vec![0.1, 0.2, 0.3]),
///  ("image3.jpg".to_string(), vec![0.4, 0.5, 0.6]),
/// ];
/// let paths_to_remove = paths_to_remove(&images);
/// ```
pub fn paths_to_remove(images: &[Embedded]) -> Vec<String> {
    find_groups(images)
        .into_iter()
        .flat_map(|group| group.into_iter().skip(1))
        .collect()
}
