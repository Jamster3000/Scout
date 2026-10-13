//! This module provides functions to record and estimate performance metrics for various operations.

use rusqlite::{Connection, params};

/// Writes performance to the database
///
/// # Arguments
/// * `conn` - A reference to the SQLite connection.
/// * `operation_type` - A string slice representing the type of operation (e.g., "indexing", "searching").
/// * `file_size` - An integer representing the size of the file involved in the operation.
/// * `duration_ms` - A 64-bit integer representing the duration of the operation in milliseconds.
///
/// # Returns
/// * `Result<(), rusqlite::Error>` - Returns Ok(()) if the operation was successful, or an error if it failed.
///
/// # Example
/// ```rust
/// let conn = Connection::open("scout.db")?;
/// record_performance(&conn, "indexing", 1024, 500)?;
/// ```
pub fn record_performance(
    conn: &Connection,
    operation_type: &str,
    file_size: i32,
    duration_ms: i64,
) -> Result<(), rusqlite::Error> {
    conn.execute(
        "INSERT INTO performance_metrics (operation_type, file_size, duration_ms, created_at)
         VALUES (?1, ?2, ?3, unixepoch('now'))",
        params![operation_type, file_size, duration_ms],
    )?;
    Ok(())
}

/// Estimates the time required for an operation based on historical performance data.
///
/// # Arguments
/// * `conn` - A reference to the SQLite connection.
/// * `operation_type` - A string slice representing the type of operation (e.g., "indexing", "searching").
/// * `file_size` - An integer representing the size of the file involved in the operation.
///
/// # Returns
/// * `Option<i64>` - Returns Some(estimated_time_in_ms) if an estimate can be made, or None if insufficient data is available.
///
/// # Example
/// ```rust
/// let conn = Connection::open("scout.db")?;
/// let estimated_time = estimate_operation_time(&conn, "indexing", 1024);
/// if let Some(time) = estimated_time {
///    println!("Estimated time: {} ms", time);
/// } else {
///   println!("Insufficient data for estimation.");
/// }
/// ```
pub fn estimate_operation_time(
    conn: &Connection,
    operation_type: &str,
    file_size: i32,
) -> Option<i64> {
    // Get the average duration and averagee file size
    let mut stmt = conn
        .prepare(
            "SELECT AVG(duration_ms), AVG(file_size)
             FROM (
                 SELECT duration_ms, file_size
                 FROM performance_metrics
                 WHERE operation_type = ?1
                 AND created_at > unixepoch('now', '-30 days')
                 ORDER BY created_at DESC
                 LIMIT 10000
             )",
        )
        .ok()?;

    // Get the average duration and average file size
    let (avg_duration, avg_size): (Option<i64>, Option<i64>) = stmt
        .query_row(params![operation_type], |row| {
            Ok((row.get(0)?, row.get(1)?))
        })
        .ok()?;

    let avg_duration = avg_duration?;
    let avg_size = avg_size.unwrap_or(0);

    //This can happen when the user is indexing for the first time and has no images in the database
    if avg_size <= 0 {
        return Some(avg_duration);
    }

    // Scale the estimate based on how the requested file_size compares to historical avg_size
    let size_ratio = (file_size as f64 / avg_size as f64).clamp(0.1, 10.0);
    Some((avg_duration as f64 * size_ratio) as i64)
}

/// Estimates the remaining time for an operation based on historical performance data and current progress.
///
/// # Arguments
/// * `conn` - A reference to the SQLite connection.
/// * `operation_type` - A string slice representing the type of operation (e.g., "indexing", "searching").
/// * `total_files` - The total number of files to be processed.
/// * `avg_file_size` - The average size of the files being processed.
/// * `done` - The number of files that have already been processed.
/// * `elapsed_ms` - The elapsed time in milliseconds for the files that have been processed.
///
/// # Returns
/// * `Option<i64>` - Returns Some(estimated_remaining_time_in_ms) if an estimate can be made, or None if insufficient data is available.
///
/// # Example
/// ```rust
/// let conn = Connection::open("scout.db")?;
/// let estimated_remaining_time = estimate_remaining_time(&conn, "indexing", 100, 1024, 50, 5000);
/// if let Some(time) = estimated_remaining_time {
///   println!("Estimated remaining time: {} ms", time);
/// } else {
///  println!("Insufficient data for estimation.");
/// }
/// ```
pub fn estimate_remaining_time(
    conn: &Connection,
    operation_type: &str,
    total_files: usize,
    avg_file_size: i32,
    done: usize,
    elapsed_ms: i64,
) -> Option<i64> {
    // Historical per-item estimate
    let hist_per_item_opt = estimate_operation_time(conn, operation_type, avg_file_size)
        .map(|ms| ms as f64);

    if total_files == 0 {
        return Some(0);
    }

    // Return the histoical total estimate if no items have been done yet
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