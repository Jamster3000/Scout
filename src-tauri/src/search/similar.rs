use crate::database::search as db_search;
use crate::models::state::AppState;
use crate::search::common::{ScoredImage, sort_by_score_desc};
use crate::search::vector::{bytes_to_embedding, cosine_similarity};
use crate::{time_block, time_end, time_start};

/// Finds the images most similar to a source image, excluding the source itself.
///
/// # Returns
/// The most similar images, highest score first. Empty if the source image has no embedding
/// for the active model family.
pub fn find_similar(source_path: &str, state: &AppState, top_n: usize) -> Vec<ScoredImage> {
    time_start!(t_similar);

    let model_family = db_search::active_model_family(state);

    let source_embedding = match db_search::get_source_embedding(state, source_path, &model_family)
    {
        Ok(Some(bytes)) => bytes_to_embedding(&bytes),
        _ => return vec![],
    };

    let candidates = match db_search::get_candidates_excluding(state, &model_family, source_path) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("[similar] failed to load candidates: {e}");
            return vec![];
        }
    };

    let mut results: Vec<ScoredImage> = candidates
        .into_iter()
        .map(|(path, bytes, ratio)| {
            let score = cosine_similarity(&source_embedding, &bytes_to_embedding(&bytes));
            (path, score, ratio)
        })
        .collect();

    time_block!("find_similar: sort + truncate", {
        sort_by_score_desc(&mut results);
        results.truncate(top_n);
    });

    time_end!(t_similar, "find_similar: total");
    results
}
