use crate::database::common::lock_connection;
use crate::models::performance_metrics::HistoricalAverage;
use crate::models::state::AppState;
use rusqlite::params;

pub fn insert_into_performance_metrics(
    state: &AppState,
    operation_type: &str,
    file_size: i32,
    duration_ms: i64,
) -> Result<(), String> {
    let conn = lock_connection(state)?;

    conn.execute(
        "INSERT INTO performance_metrics (operation_type, file_size, duration_ms, created_at)
         VALUES (?1, ?2, ?3, unixepoch('now'))",
        params![operation_type, file_size, duration_ms],
    )
    .map_err(|e| e.to_string())?;

    Ok(())
}

pub fn get_historical_average(
    state: &AppState,
    operation_type: &str,
) -> Result<Option<HistoricalAverage>, String> {
    let conn = lock_connection(state)?;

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
        .map_err(|e| e.to_string())?;

    let (avg_duration, avg_size): (Option<i64>, Option<i64>) = stmt
        .query_row(params![operation_type], |row| {
            Ok((row.get(0)?, row.get(1)?))
        })
        .map_err(|e| e.to_string())?;

    Ok(avg_duration.map(|avg_duration_ms| HistoricalAverage {
        avg_duration_ms,
        avg_file_size: avg_size.unwrap_or(0),
    }))
}
