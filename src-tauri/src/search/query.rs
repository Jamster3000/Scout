use std::collections::HashMap;

use instant_clip_tokenizer::Tokenizer;
use ort::session::Session;
use rusqlite::{params, Connection};

use super::encode::encode_text;
use super::vector::{bytes_to_embedding, cosine_similarity, normalize_embedding};
use super::{load_model_family, read_candidate, sort_by_score_desc, ScoredImage};
use crate::commands::misc::resolve_model;
use crate::config::{FEEDBACK_BOOST, WEIGHT_FACTOR_NEGATIVE_TERMS};
use crate::models::models::ModelInfo;
use crate::{time_block, time_end, time_start};

/// Selects every indexed image's path, embedding, and aspect ratio for the active model family.
const CANDIDATES_SQL: &str = "SELECT i.path, e.embedding, COALESCE(i.aspect_ratio, 1.0)
     FROM images i
     INNER JOIN embeddings e ON e.image_id = i.id AND e.model_family = ?1";

/// Selects every indexed image's path, embedding, and aspect ratio for the active model family, excluding the source image.
pub(super) const CANDIDATES_SQL_FOR_SIMILAR: &str =
    "SELECT i.path, e.embedding, COALESCE(i.aspect_ratio, 1.0)
     FROM images i
     INNER JOIN embeddings e ON e.image_id = i.id AND e.model_family = ?1
     WHERE i.path != ?2";

/// Splits a query into positive and negative terms. Terms prefixed with `-` are negative.
///
/// # Arguments
/// * `query` - A string slice representing the search query.
///
/// # Returns
/// A tuple containing the positive query string and a vector of negative terms.
fn parse_query(query: &str) -> (String, Vec<String>) {
    let mut positive = Vec::new();
    let mut negative = Vec::new();

    for part in query.split_whitespace() {
        if part.len() > 1 && part.starts_with('-') {
            negative.push(part[1..].to_string());
        } else {
            positive.push(part.to_string());
        }
    }

    (positive.join(" "), negative)
}

/// Builds the normalized query embedding: encodes the positive terms, subtracts the
/// weighted negative terms, then normalizes.
///
/// # Arguments
/// * `query` - The full search query.
/// * `tokenizer` - The tokenizer used to encode the text.
/// * `session` - The ONNX session for the text encoder.
/// * `info` - The catalogue entry for the active model.
///
/// # Returns
/// * Option<Vec<f32>> - The query embedding, or None if the positive terms could not be encoded.
fn build_query_embedding(
    query: &str,
    tokenizer: &Tokenizer,
    session: &mut Session,
    info: &ModelInfo,
) -> Option<Vec<f32>> {
    let (positive_query, negative_queries) = parse_query(query);

    let mut embedding = encode_text(&positive_query, tokenizer, session, info);
    if embedding.is_empty() {
        return None;
    }

    for term in negative_queries {
        let negative = encode_text(&term, tokenizer, session, info);
        if negative.len() != embedding.len() {
            // This term failed to encode, so skip it rather than index out of bounds.
            continue;
        }
        for (e, n) in embedding.iter_mut().zip(&negative) {
            *e -= n * WEIGHT_FACTOR_NEGATIVE_TERMS;
        }
    }

    normalize_embedding(&mut embedding);
    Some(embedding)
}

/// Loads the user's feedback for a query. Maps each image path to its signal:
/// 1 boosts the image, -1 excludes it.
///
/// # Arguments
/// * `conn` - A reference to the SQLite database connection.
/// * `query` - A string slice representing the search query.
///
/// # Returns
/// * HashMap<String, i32> - Feedback signals keyed by image path. Empty on any database error.
fn load_feedback(conn: &Connection, query: &str) -> HashMap<String, i32> {
    let Ok(mut stmt) = conn.prepare("SELECT path, signal FROM feedback WHERE query = ?1") else {
        return HashMap::new();
    };
    let Ok(rows) = stmt.query_map(params![query], |row| {
        Ok((row.get::<_, String>(0)?, row.get::<_, i32>(1)?))
    }) else {
        return HashMap::new();
    };
    rows.filter_map(Result::ok).collect()
}

/// Searches for images in the database that match the provided text query.
/// Supports negative terms (prefix with `-`) and per-query feedback.
///
/// The active model is read from the settings table, so its context length and
/// text inputs come from the catalogue entry for that model.
///
/// # Arguments
/// * `query` - A string slice representing the search query.
/// * `tokenizer` - A reference to the Tokenizer used for encoding the text.
/// * `session` - A mutable reference to the ONNX Session used for running the model.
/// * `conn` - A reference to the SQLite database connection.
///
/// # Returns
/// * Vec<ScoredImage> - Matching images with their score and aspect ratio, highest score first.
///   Empty if the query could not be encoded.
///
/// # Example
/// ```ignore
/// let results = search("sunset beach -people", &tokenizer, &mut session, &conn);
/// for (path, score, ratio) in results {
///     println!("Path: {}, Score: {}, Aspect Ratio: {}", path, score, ratio);
/// }
/// ```
pub fn search(
    query: &str,
    tokenizer: &Tokenizer,
    session: &mut Session,
    conn: &Connection,
) -> Vec<ScoredImage> {
    time_start!(t_search);

    let model_family = load_model_family(conn);
    let info = resolve_model(&model_family);

    let Some(query_embedding) = build_query_embedding(query, tokenizer, session, &info) else {
        time_end!(t_search, "search: total (encode failed)");
        return vec![];
    };

    let feedback = load_feedback(conn, query);

    let Ok(mut stmt) = conn.prepare(CANDIDATES_SQL) else {
        return vec![];
    };
    let Ok(rows) = stmt.query_map(params![model_family], read_candidate) else {
        return vec![];
    };

    let score_row = |(path, bytes, ratio): (String, Vec<u8>, f32)| {
        let signal = feedback.get(&path).copied().unwrap_or(0);
        if signal == -1 {
            return None;
        }
        let mut score = cosine_similarity(&query_embedding, &bytes_to_embedding(&bytes));
        if signal == 1 {
            score *= FEEDBACK_BOOST;
        }
        Some((path, score, ratio))
    };

    let mut results: Vec<ScoredImage> = rows.filter_map(Result::ok).filter_map(score_row).collect();

    time_block!("search: sort", {
        sort_by_score_desc(&mut results);
    });

    time_end!(t_search, "search: total");
    results
}
