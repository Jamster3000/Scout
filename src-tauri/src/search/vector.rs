/// Computes the dot product of two vectors. For unit-length inputs this equals cosine similarity.
///
/// # Arguments
/// * `a` - A slice of f32 values representing the first vector.
/// * `b` - A slice of f32 values representing the second vector.
///
/// # Returns
/// * f32 - The cosine similarity between the two vectors.
pub(super) fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

/// Converts little-endian f32 bytes, as stored in SQLite, back into a vector.
/// A trailing partial chunk (fewer than 4 bytes) is ignored.
///
/// # Arguments
/// * `bytes` - A slice of u8 values representing the byte data.
///
/// # Returns
/// * Vec<f32> - A vector of f32 values converted from the byte slice.
pub(super) fn bytes_to_embedding(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect()
}

/// Normalizes an embedding vector in place to have a unit norm.
/// Zero vectors are left unchanged.
///
/// # Arguments
/// * `embedding` - A mutable slice of f32 values representing the embedding to normalize.
pub(super) fn normalize_embedding(embedding: &mut [f32]) {
    let norm: f32 = embedding.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm > 0.0 {
        for x in embedding.iter_mut() {
            *x /= norm;
        }
    }
}