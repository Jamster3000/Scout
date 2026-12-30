use crate::search::common::{ScoredImage, load_model_family, read_candidate, sort_by_score_desc};
use crate::search::query::CANDIDATES_SQL_FOR_SIMILAR;
use crate::search::vector::{bytes_to_embedding, cosine_similarity};
use crate::{time_block, time_end, time_start};
use rusqlite::{Connection, params};

/// Loads the stored embedding for one image under the active model family.
const SOURCE_EMBEDDING_SQL: &str = "SELECT e.embedding
     FROM images i
     INNER JOIN embeddings e ON e.image_id = i.id AND e.model_family = ?2
     WHERE i.path = ?1";

/// Finds the images most similar to a source image, excluding the source itself.
///
/// # Arguments
/// * `source_path` - A string slice holding the path of the image to compare against.
/// * `conn` - A reference to the SQLite database connection.
/// * `top_n` - The maximum number of results to return.
///
/// # Returns
/// * Vec<ScoredImage> - The most similar images, highest score first. Empty if the source
///   image has no embedding for the active model family.
pub fn find_similar(source_path: &str, conn: &Connection, top_n: usize) -> Vec<ScoredImage> {
    time_start!(t_similar);

    let model_family = load_model_family(conn);

    let source_embedding = match conn.query_row(
        SOURCE_EMBEDDING_SQL,
        params![source_path, model_family],
        |r| r.get::<_, Vec<u8>>(0),
    ) {
        Ok(bytes) => bytes_to_embedding(&bytes),
        Err(_) => return vec![],
    };

    let Ok(mut stmt) = conn.prepare(CANDIDATES_SQL_FOR_SIMILAR) else {
        return vec![];
    };
    let Ok(rows) = stmt.query_map(params![model_family, source_path], read_candidate) else {
        return vec![];
    };

    let mut results: Vec<ScoredImage> = rows
        .filter_map(Result::ok)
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
