//! Shared types and sorting for search results.

/// A search hit: (image path, similarity score, aspect ratio).
pub type ScoredImage = (String, f32, f32);

/// Sorts hits by score, highest first. Uses `total_cmp`, so a NaN score can't panic.
pub fn sort_by_score_desc(results: &mut [ScoredImage]) {
    results.sort_by(|a, b| b.1.total_cmp(&a.1));
}
