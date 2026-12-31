//! This module provides functions to record and estimate performance metrics for various operations.

use crate::database::performance_metrics::{self};
use crate::models::performance_metrics::HistoricalAverage;
use crate::models::state::AppState;

/// Writes performance to the database
///
/// # Arguments
/// * `state` - The application state containing the database connection.
/// * `operation_type` - A string slice representing the type of operation (e.g., "indexing", "searching").
/// * `file_size` - An integer representing the size of the file involved in the operation.
/// * `duration_ms` - A 64-bit integer representing the duration of the operation in milliseconds.
///
/// # Returns
/// * `Result<(), String>` - Returns Ok(()) if the operation was successful, or an error if it failed.
pub fn record_performance(
    state: &AppState,
    operation_type: &str,
    file_size: i32,
    duration_ms: i64,
) -> Result<(), String> {
    performance_metrics::insert_into_performance_metrics(
        state,
        operation_type,
        file_size,
        duration_ms,
    )
}

/// Estimates the time required for an operation based on its historical average.
///
/// # Arguments
/// * `history` - The historical average for this operation, or `None` if there is no history yet.
/// * `file_size` - An integer representing the size of the file involved in the operation.
///
/// # Returns
/// * `Option<i64>` - Returns Some(estimated_time_in_ms) if an estimate can be made, or None if insufficient data is available.
pub fn estimate_operation_time(history: Option<&HistoricalAverage>, file_size: i32) -> Option<i64> {
    let history = history?;
    let avg_duration = history.avg_duration_ms;
    let avg_size = history.avg_file_size;

    //This can happen when the user is indexing for the first time and has no images in the database
    if avg_size <= 0 {
        return Some(avg_duration);
    }

    // Scale the estimate based on how the requested file_size compares to historical avg_size
    let size_ratio = (file_size as f64 / avg_size as f64).clamp(0.1, 10.0);
    Some((avg_duration as f64 * size_ratio) as i64)
}

/// Estimates the remaining time for an operation based on its historical average and current progress.
///
/// # Arguments
/// * `history` - The historical average for this operation, or `None` if there is no history yet.
/// * `total_files` - The total number of files to be processed.
/// * `avg_file_size` - The average size of the files being processed.
/// * `done` - The number of files that have already been processed.
/// * `elapsed_ms` - The elapsed time in milliseconds for the files that have been processed.
///
/// # Returns
/// * `Option<i64>` - Returns Some(estimated_remaining_time_in_ms) if an estimate can be made, or None if insufficient data is available.
pub fn estimate_remaining_time(
    history: Option<&HistoricalAverage>,
    total_files: usize,
    avg_file_size: i32,
    done: usize,
    elapsed_ms: i64,
) -> Option<i64> {
    // Historical per-item estimate
    let hist_per_item_opt = estimate_operation_time(history, avg_file_size).map(|ms| ms as f64);

    if total_files == 0 {
        return Some(0);
    }

    // Return the historical total estimate if no items have been done yet
    if done == 0 {
        if let Some(h) = hist_per_item_opt {
            let total_est = (h * total_files as f64).round() as i64;
            return Some(total_est.max(0));
        }
        return None;
    }

    let avg_current = (elapsed_ms as f64) / (done as f64);

    let k = 2.0_f64;
    let alpha = (done as f64) / ((done as f64) + k);
    let per_item = if let Some(hist) = hist_per_item_opt {
        alpha * avg_current + (1.0 - alpha) * hist
    } else {
        avg_current
    };

    let remaining_count = (total_files.saturating_sub(done)) as f64;
    let remaining_ms = (per_item * remaining_count).round() as i64;

    Some(remaining_ms.max(0))
}
