use crate::commands::misc::resolve_model;
use crate::config::{FEEDBACK_BOOST, WEIGHT_FACTOR_NEGATIVE_TERMS};
use crate::database::search as db_search;
use crate::models::models::ModelInfo;
use crate::models::state::AppState;
use crate::search::common::{ScoredImage, sort_by_score_desc};
use crate::search::encode::encode_text;
use crate::search::vector::{bytes_to_embedding, cosine_similarity, normalize_embedding};
use crate::{time_block, time_end, time_start};
use ort::session::Session;
use tokenizers::Tokenizer;

/// Splits a query into positive and negative terms. Terms prefixed with `-` are negative.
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

/// Searches for images that match the text query. Supports negative terms (prefix with `-`)
/// and per-query feedback.
///
/// The session must be locked by the caller. Database access goes through `state`, which locks
/// the connection for each query, so the connection isn't held during scoring.
///
/// # Returns
/// Matching images with their score and aspect ratio, highest score first.
/// Empty if the query could not be encoded.
pub fn search(
    query: &str,
    tokenizer: &Tokenizer,
    session: &mut Session,
    state: &AppState,
) -> Vec<ScoredImage> {
    time_start!(t_search);

    let model_family = db_search::active_model_family(state);
    let info = resolve_model(&model_family);

    let Some(query_embedding) = build_query_embedding(query, tokenizer, session, &info) else {
        time_end!(t_search, "search: total (encode failed)");
        return vec![];
    };

    let feedback = db_search::get_feedback(state, query).unwrap_or_default();

    let candidates = match db_search::get_candidates(state, &model_family) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("[search] failed to load candidates: {e}");
            return vec![];
        }
    };

    let score_candidate = |(path, bytes, ratio): (String, Vec<u8>, f32)| -> Option<ScoredImage> {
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

    let mut results: Vec<ScoredImage> =
        candidates.into_iter().filter_map(score_candidate).collect();

    time_block!("search: sort", {
        sort_by_score_desc(&mut results);
    });

    time_end!(t_search, "search: total");
    results
}
