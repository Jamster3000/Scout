use crate::config::DATABASE_FILE_NAME;
use crate::state::AppState;
use ort::session::Session;
use std::sync::{Arc, Mutex};
use tauri::Emitter;
use tauri::Manager;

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

pub fn run() {
    // Enable ONNX Runtime verbose logging
    std::env::set_var("ORT_RUST_LOG", "verbose");

    let exe_dir = std::env::current_exe()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf();

    //Ensures the paths are correct for build release
    let (models_dir, db_path) = if cfg!(debug_assertions) {
        let root_dir = exe_dir.join("..").join("..").join("..");
        (root_dir.join("models"), root_dir.join(DATABASE_FILE_NAME))
    } else {
        (
            exe_dir.join("_up_").join("models"),
            exe_dir.join(DATABASE_FILE_NAME),
        )
    };

    tauri::Builder::default()
        .plugin(tauri_plugin_process::init())
        .plugin(tauri_plugin_opener::init())
        .plugin(tauri_plugin_dialog::init())
        .plugin(tauri_plugin_notification::init())
        .setup(move |app| {
            #[cfg(desktop)]
            app.handle()
                .plugin(tauri_plugin_updater::Builder::new().build())?;

            // Check if there are any models already downloaded onto the local system
            let catalogue: Vec<models::models::ModelInfo> =
                serde_json::from_str(models::models::MODELS_JSON).expect("invalid models.json");
            let any_installed = model_files::any_installed(&models_dir, &catalogue);
            println!("Models installed on disk: {any_installed}");

            let conn = time_block!("Initialize database connection", {
                let mut c = db::open(db_path.to_str().unwrap()).unwrap();
                settings_sync::sync(&mut c).expect("failed to sync settings");
                Arc::new(Mutex::new(c))
            });

            if !any_installed {
                println!("No models installed. Downloading default model.");
                if let Some(default) = catalogue.first().cloned() {
                    let handle = app.handle().clone();
                    let root = models_dir.clone();
                    std::thread::spawn(move || {
                        model_files::download_model_with_events(&handle, &root, &default);
                    });
                }
                return Ok(());
            }

            // ONNX Runtime allows one environment per process. It's created once here,
            // kept in AppState, and shared by every session.
            let ort_env = ort::init()
                .build()
                .expect("failed to initialise ONNX Runtime");

            let image_model_path = {
                let db = conn.lock().unwrap();
                get_setting(&db, "image_model")
            };

            let text_model_path = {
                let db = conn.lock().unwrap();
                get_setting(&db, "text_model")
            };

            let model_family = {
                let db = conn.lock().unwrap();
                get_setting(&db, "model_family")
            };

            let mut providers = Vec::new();

            #[cfg(any(target_os = "windows", target_os = "linux"))]
            {
                // Windows/Linux builds get NVIDIA CUDA acceleration
                providers.push(ort::ep::CUDA::default().build());
            }

            #[cfg(target_os = "macos")]
            {
                // Mac builds get Apple Silicon Neural Engine acceleration
                providers.push(ort::ep::CoreML::default().build());
            }

            let image_session = time_block!("Initialize image session", {
                Arc::new(Mutex::new(
                    Session::builder(&ort_env)
                        .unwrap()
                        .with_execution_providers(&providers)
                        .unwrap()
                        .commit_from_file(
                            models_dir
                                .join(image_model_path.replace("/", std::path::MAIN_SEPARATOR_STR)),
                        )
                        .unwrap(),
                ))
            });

            let text_session = time_block!("Initialize text session", {
                Arc::new(Mutex::new(
                    Session::builder(&ort_env)
                        .unwrap()
                        .with_execution_providers(&providers)
                        .unwrap()
                        .commit_from_file(
                            models_dir
                                .join(text_model_path.replace("/", std::path::MAIN_SEPARATOR_STR)),
                        )
                        .unwrap(),
                ))
            });

            let tokenizer = time_block!("Initialize tokenizer", {
                Arc::new(Mutex::new(
                    state::load_tokenizer(&models_dir, &model_family)
                        .expect("failed to load tokenizer"),
                ))
            });

            let image_session_watcher = Arc::clone(&image_session);
            let conn_watcher = Arc::clone(&conn);

            // Manage the state
            app.manage(state::AppState {
                ort_env,
                image_session,
                text_session,
                conn,
                tokenizer,
                hwnd: 0.into(),
                models_dir,
            });

            let hwnd = app
                .get_webview_window("main")
                .and_then(|w| w.hwnd().ok())
                .map(|h| h.0 as isize)
                .unwrap_or(0);

            app.state::<AppState>().hwnd_set(hwnd);

            let handle = app.handle().clone();
            let handle2 = app.handle().clone();
            watcher::startup_auto_index(
                Arc::clone(&image_session_watcher),
                Arc::clone(&conn_watcher),
                handle,
            );
            watcher::start_watching(image_session_watcher, conn_watcher, handle2);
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
