use crate::commands::misc::resolve_model;
use crate::config::{
    ALL_IMAGE_EXTENSIONS, BATCH_SIZE, CHANNEL_BUFFER, COMMIT_INTERVAL, DIR_COUNT_CONDITION,
    DIR_WALK_DEPTH, FILE_COUNT_CONDITION,
};
use crate::database::embeddings::{self, IndexedImage};
use crate::database::settings;
use crate::diagnostics::performance::estimate_remaining_time;
use crate::indexer::decode;
use crate::indexer::embed;
use crate::models::index::{DecodedImage, IndexRun, PendingBatch};
use crate::models::models::ModelSpec;
use crate::models::performance_metrics::HistoricalAverage;
use crate::models::state::AppState;
use crate::{time_block, time_end, time_start};
use ort::session::Session;
use rayon::prelude::*;
use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::{Arc, mpsc};
use std::thread;
use std::time::Instant;
use tauri::{AppHandle, Emitter};

#[inline]
pub fn is_image(path: &Path) -> bool {
    path.extension()
        .and_then(|ext| ext.to_str())
        .map(|ext_str| {
            ALL_IMAGE_EXTENSIONS
                .iter()
                .any(|&expected| expected.eq_ignore_ascii_case(ext_str))
        })
        .unwrap_or(false)
}

/// Determines whether to use jwalk or walkdir based on directory structure.
/// jwalk has overhead for small/flat directories so we probe first.
fn choose_walker(dir: &Path) -> bool {
    let mut dir_count = 0;
    let mut file_count = 0;
    for entry in walkdir::WalkDir::new(dir)
        .max_depth(DIR_WALK_DEPTH)
        .into_iter()
        .filter_map(Result::ok)
    {
        if entry.file_type().is_dir() {
            dir_count += 1;
        } else if entry.file_type().is_file() {
            file_count += 1;
        }
        if dir_count >= DIR_COUNT_CONDITION || file_count > FILE_COUNT_CONDITION {
            return true;
        }
    }
    false
}

/// Collects unindexed image paths from a directory, skipping already-embedded
/// images for the current model family and excluded types.
fn collect_paths(
    dir: &Path,
    known: &HashSet<String>,
    excluded_types: &[String],
    use_jwalker: bool,
) -> (Vec<PathBuf>, u64) {
    let mut total_bytes: u64 = 0;
    let mut paths = Vec::new();

    macro_rules! process_entry {
        ($path:expr, $metadata_fn:expr) => {
            if !is_image($path) {
                continue;
            }
            if let Some(ext) = $path.extension().and_then(|e| e.to_str()) {
                let ext_lower = ext.to_ascii_lowercase();
                if excluded_types.iter().any(|x| x == &ext_lower) {
                    continue;
                }
            }
            let path_str = $path.to_string_lossy();
            if known.contains(path_str.as_ref()) {
                continue;
            }
            if let Some(size) = $metadata_fn {
                total_bytes += size;
            }
            paths.push($path.to_path_buf());
        };
    }

    if use_jwalker {
        for entry in jwalk::WalkDir::new(dir).into_iter().filter_map(Result::ok) {
            if !entry.file_type().is_file() {
                continue;
            }
            let path = entry.path();
            process_entry!(&path, entry.metadata().ok().map(|m| m.len()));
        }
    } else {
        for entry in walkdir::WalkDir::new(dir)
            .into_iter()
            .filter_map(Result::ok)
        {
            if !entry.file_type().is_file() {
                continue;
            }
            let path = entry.path();
            process_entry!(path, entry.metadata().ok().map(|m| m.len()));
        }
    }

    (paths, total_bytes)
}

/// Runs the model over a pending batch. No database access here, so no lock is held during inference.
fn embed_batch(
    session: &mut Session,
    batch: &mut PendingBatch,
    paths: &[PathBuf],
    image_size: usize,
    flat_buf: &mut Vec<f32>,
) -> Vec<IndexedImage> {
    let n = batch.len();
    if n == 0 {
        return Vec::new();
    }

    flat_buf.clear();
    for pix in &batch.pixels {
        flat_buf.extend_from_slice(pix);
    }

    let bytes = embed::run_batch(session, flat_buf, n, image_size);
    let stride = bytes.len() / n;

    let taken = std::mem::take(batch);
    bytes
        .chunks(stride)
        .zip(taken.thumbnails)
        .zip(taken.aspect_ratios)
        .zip(taken.raw_previews)
        .enumerate()
        .map(
            |(i, (((embedding, thumbnail), aspect_ratio), raw_preview))| IndexedImage {
                path: paths[taken.indices[i]].to_string_lossy().into_owned(),
                thumbnail,
                aspect_ratio,
                raw_preview,
                embedding: embedding.to_vec(),
            },
        )
        .collect()
}

/// Saves the embedded images collected so far in one transaction, then clears the list.
fn save_pending(state: &AppState, model_family: &str, pending: &mut Vec<IndexedImage>) -> usize {
    if pending.is_empty() {
        return 0;
    }
    let count = pending.len();
    if let Err(e) = embeddings::save_indexed_batch(state, model_family, pending) {
        eprintln!("[index] failed to save images: {e}");
    }
    pending.clear();
    count
}

/// Indexes a directory. `history` is the operation's historical average, fetched by the caller
/// beforehand. Database access goes through `state`, which locks the connection per call, so no
/// connection lock is held across embedding.
pub fn index_directory<F>(
    dir: &str,
    session: &mut Session,
    state: &AppState,
    thumbnail_size: u32,
    history: Option<HistoricalAverage>,
    mut on_progress: F,
    app: AppHandle,
) -> IndexRun
where
    F: FnMut(usize, usize, Option<i64>),
{
    time_start!(t_index);

    let model_family = settings::get_settings_model_family(state).unwrap_or_else(|e| {
        eprintln!("[index] model family unavailable, using default: {e}");
        "CLIP ViT-B-16".to_string()
    });
    let spec = ModelSpec::from_info(&resolve_model(&model_family));

    // Paths that already have an embedding for this model family can be skipped entirely.
    let known: HashSet<String> = time_block!("index: load known paths from DB", {
        embeddings::get_embedded_paths(state, &model_family).unwrap_or_else(|e| {
            eprintln!("[index] failed to load known paths: {e}");
            HashSet::new()
        })
    });

    let dir_path = Path::new(dir);
    let excluded_types = settings::get_excluded_file_types(state);

    let _ = app.emit("header-status-set", "Checking for images to index...");

    let (paths, avg_file_size) = time_block!("index: directory walk & size calculation", {
        let use_jwalker = choose_walker(dir_path);
        let (collected_paths, total_bytes) =
            collect_paths(dir_path, &known, &excluded_types, use_jwalker);
        let avg = if !collected_paths.is_empty() {
            (total_bytes / collected_paths.len() as u64).min(i32::MAX as u64) as i32
        } else {
            0
        };
        (collected_paths, avg)
    });

    let total = paths.len();
    if total == 0 {
        on_progress(0, 0, None);
        return IndexRun {
            avg_file_size: 0,
            durations_ms: Vec::new(),
        };
    }
    eprintln!("[timing] index: {} new images to process", total);

    let (tx, rx) = mpsc::sync_channel::<DecodedImage>(CHANNEL_BUFFER);

    let paths = Arc::new(paths);
    let paths_clone = Arc::clone(&paths);

    let producer = thread::spawn(move || {
        paths_clone
            .par_iter()
            .enumerate()
            .for_each(|(index, path)| {
                let started = Instant::now();
                if let Some((pixels, thumbnail, aspect_ratio, raw_preview)) =
                    decode::load_image(path.as_path(), thumbnail_size, spec)
                {
                    let _ = tx.send(DecodedImage {
                        index,
                        pixels,
                        thumbnail,
                        aspect_ratio,
                        raw_preview,
                        started,
                    });
                }
            });
    });

    let mut batch = PendingBatch::default();
    let mut flat_buf: Vec<f32> = Vec::with_capacity(BATCH_SIZE * 3 * spec.size * spec.size);
    // Embedded images waiting to be saved. Saved every COMMIT_INTERVAL images, not every batch.
    let mut pending: Vec<IndexedImage> = Vec::with_capacity(COMMIT_INTERVAL);
    // Counts embedded images, so progress keeps moving between commits.
    let mut embedded = 0;
    let mut perf_records: Vec<i64> = Vec::new();
    let index_start = Instant::now();

    time_start!(t_pipeline);

    for decoded in rx.iter() {
        let started = decoded.started;
        batch.push(decoded);

        if batch.len() >= BATCH_SIZE {
            pending.extend(embed_batch(
                session,
                &mut batch,
                &paths,
                spec.size,
                &mut flat_buf,
            ));
            embedded = pending.len().max(embedded);

            perf_records.push(started.elapsed().as_millis() as i64);

            if pending.len() >= COMMIT_INTERVAL {
                save_pending(state, &model_family, &mut pending);
            }

            let elapsed_ms = index_start.elapsed().as_millis() as i64;
            let estimate = estimate_remaining_time(
                history.as_ref(),
                total,
                avg_file_size,
                embedded,
                elapsed_ms,
            );

            on_progress(embedded, total, estimate);
        }
    }

    pending.extend(embed_batch(
        session,
        &mut batch,
        &paths,
        spec.size,
        &mut flat_buf,
    ));
    save_pending(state, &model_family, &mut pending);

    on_progress(total, total, Some(0));
    time_end!(t_pipeline, "index: load+infer+insert pipeline");

    time_end!(t_index, "index: total wall time");
    producer.join().ok();

    IndexRun {
        avg_file_size,
        durations_ms: perf_records,
    }
}
