//! Retrieves thumbnails and raw previews for a list of image paths from the SQLite database.

use rusqlite::{params_from_iter, Connection};
use std::collections::HashMap;

/// Retrieves thumbnails and raw previews for a list of image paths.
/// Results come back in the same order as `paths`. Paths not found in the database are skipped.
///
/// # Arguments
/// * `paths` - A slice of strings representing the image paths to retrieve thumbnails for.
/// * `conn` - A reference to the SQLite database connection.
///
/// # Returns
/// A vector of tuples containing the image path, thumbnail bytes, and optional raw preview bytes.
///
/// # Example
/// ```ignore
/// let thumbnails = get_thumbnails(&["image1.jpg".to_string(), "image2.jpg".to_string()], &conn);
/// for (path, thumb, raw) in thumbnails {
///     println!("Path: {}, Thumbnail Size: {}, Raw Preview Size: {}", path, thumb.len(), raw.as_ref().map_or(0, |r| r.len()));
/// }
/// ```
pub fn get_thumbnails(
    paths: &[String],
    conn: &Connection,
) -> Vec<(String, Vec<u8>, Option<Vec<u8>>)> {
    if paths.is_empty() {
        return vec![];
    }

    let placeholders = vec!["?"; paths.len()].join(", ");
    let sql =
        format!("SELECT path, thumbnail, raw_preview FROM images WHERE path IN ({placeholders})");

    let Ok(mut stmt) = conn.prepare(&sql) else {
        return vec![];
    };
    let Ok(rows) = stmt.query_map(params_from_iter(paths.iter()), |row| {
        Ok((
            row.get::<_, String>(0)?,
            row.get::<_, Vec<u8>>(1).unwrap_or_default(),
            row.get::<_, Option<Vec<u8>>>(2).ok().flatten(),
        ))
    }) else {
        return vec![];
    };

    let mut by_path: HashMap<String, (Vec<u8>, Option<Vec<u8>>)> = rows
        .filter_map(Result::ok)
        .map(|(path, thumb, raw)| (path, (thumb, raw)))
        .collect();

    // Walk the requested paths in order so the output matches the input order.
    paths
        .iter()
        .filter_map(|p| {
            by_path
                .remove(p)
                .map(|(thumb, raw)| (p.clone(), thumb, raw))
        })
        .collect()
}
