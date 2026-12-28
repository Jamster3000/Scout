use crate::config::DATABASE_FILE_NAME;
use crate::state::AppState;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use tauri::{Emitter, Manager};

mod commands;
mod config;
mod db;
mod diagnostics;
mod duplicate;
mod indexer;
mod model_files;
mod models;
mod platform;
mod search;
mod settings_sync;
mod state;
mod watcher;

pub fn get_setting(conn: &rusqlite::Connection, key: &str) -> String {
    conn.query_row("SELECT value FROM settings WHERE key = ?1", [key], |row| {
        row.get(0)
    })
    .unwrap_or_else(|_| settings_sync::default_value(key).unwrap_or("").to_string())
}

fn resolve_paths() -> (PathBuf, PathBuf) {
    let exe_dir = std::env::current_exe()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf();

    if cfg!(debug_assertions) {
        let root_dir = exe_dir.join("..").join("..").join("..");
        (root_dir.join("models"), root_dir.join(DATABASE_FILE_NAME))
    } else {
        (
            exe_dir.join("_up_").join("models"),
            exe_dir.join(DATABASE_FILE_NAME),
        )
    }
}

pub fn run() {
    // Enable ONNX Runtime verbose logging
    std::env::set_var("ORT_RUST_LOG", "verbose");

    let (models_dir, db_path) = resolve_paths();

    tauri::Builder::default()
        .plugin(tauri_plugin_process::init())
        .plugin(tauri_plugin_opener::init())
        .plugin(tauri_plugin_dialog::init())
        .plugin(tauri_plugin_notification::init())
        .setup(move |app| {
            #[cfg(desktop)]
            app.handle()
                .plugin(tauri_plugin_updater::Builder::new().build())?;

            let catalogue: Vec<models::models::ModelInfo> =
                serde_json::from_str(models::models::MODELS_JSON).expect("invalid models.json");
            let any_installed = model_files::any_installed(&models_dir, &catalogue);
            println!("Models installed on disk: {any_installed}");

            let conn = time_block!("Initialize database connection", {
                let mut c = db::open(db_path.to_str().unwrap()).unwrap();
                settings_sync::sync(&mut c).expect("failed to sync settings");
                Arc::new(Mutex::new(c))
            });

            // ONNX Runtime allows one environment per process, shared by every session.
            let ort_env = ort::init()
                .build()
                .expect("failed to initialise ONNX Runtime");

            let models_root = models_dir.clone();
            app.manage(AppState {
                ort_env,
                image_session: Arc::new(Mutex::new(None)),
                text_session: Arc::new(Mutex::new(None)),
                tokenizer: Arc::new(Mutex::new(None)),
                conn,
                hwnd: 0.into(),
                models_dir,
            });

            let state = app.state::<AppState>();

            let hwnd = app
                .get_webview_window("main")
                .and_then(|w| w.hwnd().ok())
                .map(|h| h.0 as isize)
                .unwrap_or(0);
            state.hwnd_set(hwnd);

            if any_installed {
                if let Err(e) = state::load_models(&state) {
                    eprintln!("[startup] failed to load models: {e}");
                }
            } else if let Some(default) = catalogue.first().cloned() {
                println!("No models installed. Downloading default model.");
                let handle = app.handle().clone();
                std::thread::spawn(move || {
                    model_files::download_model_with_events(&handle, &models_root, &default);
                });
            }

            // Both always start. They skip work while no model is loaded.
            watcher::startup_auto_index(
                Arc::clone(&state.image_session),
                Arc::clone(&state.conn),
                app.handle().clone(),
            );
            watcher::start_watching(
                Arc::clone(&state.image_session),
                Arc::clone(&state.conn),
                app.handle().clone(),
            );

            Ok(())
        })
        .invoke_handler(tauri::generate_handler![
            commands::index::index_directory,
            commands::search::search,
            commands::thumbnail::get_thumbnails,
            commands::index::get_indexed_count,
            commands::database::delete_from_db,
            commands::database::delete_from_system,
            commands::misc::open_path,
            commands::folder::show_in_folder,
            commands::misc::find_similar,
            commands::misc::mark_feedback,
            commands::misc::remove_feedback,
            commands::folder::save_folder,
            commands::settings::set_setting,
            commands::settings::get_settings,
            commands::thumbnail::regenerate_thumbnails,
            commands::duplicate::remove_duplicates,
            commands::duplicate::find_duplicates,
            commands::folder::get_folder_stats,
            commands::folder::set_folder_auto_index,
            commands::index::unindex_folder,
            commands::database::delete_folder_from_system,
            commands::database::clear_database,
            commands::collection::create_collection,
            commands::collection::get_collections,
            commands::collection::rename_collection,
            commands::collection::delete_collection,
            commands::collection::add_to_collection,
            commands::collection::remove_from_collection,
            commands::collection::get_collection_items,
            commands::collection::is_image_in_collection,
            commands::collection::get_image_collections,
            commands::collection::get_collection_count,
            commands::misc::get_available_models,
            commands::misc::reload_model,
        ])
        .on_window_event(|window, event| {
            if let tauri::WindowEvent::CloseRequested { api, .. } = event {
                if let Some(state) = window.try_state::<AppState>() {
                    if state.image_session.try_lock().is_err() {
                        api.prevent_close();
                        let _ = window.emit("close-requested-while-indexing", ());
                    }
                }
            }
        })
        .run(tauri::generate_context!())
        .expect("error while running tauri application");
}
