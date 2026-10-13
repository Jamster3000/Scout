//! Search over the indexed image database: text queries, similar-image lookup,
//! and thumbnail retrieval.

mod encode;
mod query;
mod similar;
mod thumbnails;
mod vector;

use rusqlite::{params, Connection, Row};

pub use encode::load_tokenizer;
pub use query::search;
pub use similar::find_similar;
pub use thumbnails::get_thumbnails;

/// Model family used when the `settings` table has no `model_family` entry.
pub const DEFAULT_MODEL_FAMILY: &str = "CLIP ViT-B-16";

/// A search hit: (image path, similarity score, aspect ratio).
pub type ScoredImage = (String, f32, f32);

/// Reads the active model family from the `settings` table.
///
/// # Arguments
/// * `conn` - A reference to the SQLite database connection.
///
/// # Returns
/// * String - The model family name, or `DEFAULT_MODEL_FAMILY` if none is set.
fn load_model_family(conn: &Connection) -> String {
    conn.query_row(
        "SELECT value FROM settings WHERE key = 'model_family'",
        [],
        |r| r.get::<_, String>(0),
    )
    .unwrap_or_else(|_| DEFAULT_MODEL_FAMILY.to_string())
}

/// Reads a candidate row selected as `path, embedding, aspect_ratio`.
///
/// # Arguments
/// * `row` - A reference to the current database row.
///
/// # Returns
/// * `rusqlite::Result<(String, Vec<u8>, f32)>` - The path, raw embedding bytes, and aspect ratio.
fn read_candidate(row: &Row) -> rusqlite::Result<(String, Vec<u8>, f32)> {
    Ok((
        row.get(0)?,
        row.get(1)?,
        row.get::<_, f32>(2).unwrap_or(1.0),
    ))
}

/// Sorts hits by score, highest first. Uses `total_cmp`, so a NaN score can't panic.
///
/// # Arguments
/// * `results` - A mutable slice of scored hits to sort in place.
fn sort_by_score_desc(results: &mut [ScoredImage]) {
    results.sort_by(|a, b| b.1.total_cmp(&a.1));
}