use crate::model_files;
use crate::models::models::{MODELS_JSON, ModelInfo};
use crate::state::AppState;
use serde::Serialize;
use std::fs;
use std::path::Path;
use tauri::{AppHandle, State};

#[derive(Serialize)]
pub struct ModelStatus {
    pub id: String,
    pub name: String,
    pub description: String,
    pub trade_offs: String,
    pub installed: bool,
    pub active: bool,
    pub size_bytes: u64,
}

fn load_catalogue() -> Result<Vec<ModelInfo>, String> {
    serde_json::from_str(MODELS_JSON).map_err(|e| format!("models.json is invalid: {e}"))
}

fn active_family(state: &AppState) -> Result<String, String> {
    let conn = state.conn.lock().map_err(|e| e.to_string())?;
    Ok(crate::get_setting(&conn, "model_family"))
}

#[tauri::command]
pub fn get_model_status(state: State<AppState>) -> Result<Vec<ModelStatus>, String> {
    let catalogue = load_catalogue()?;
    let active = active_family(&state)?;

    Ok(catalogue
        .iter()
        .map(|m| ModelStatus {
            id: m.id.clone(),
            name: m.name.clone(),
            description: m.description.clone(),
            trade_offs: m.trade_offs.clone(),
            installed: model_files::is_installed(&state.models_dir, m),
            active: m.id == active,
            size_bytes: m.download.files.iter().map(|f| f.size).sum(),
        })
        .collect())
}

#[tauri::command]
pub fn start_model_download(
    model_id: String,
    app: AppHandle,
    state: State<AppState>,
) -> Result<(), String> {
    let catalogue = load_catalogue()?;
    let model = catalogue
        .into_iter()
        .find(|m| m.id == model_id)
        .ok_or_else(|| format!("unknown model: {model_id}"))?;

    if model_files::is_installed(&state.models_dir, &model) {
        return Err("This model is already downloaded.".to_string());
    }

    model_files::spawn_download(&app, state.models_dir.clone(), model)
}

#[tauri::command]
pub fn delete_model(model_id: String, state: State<AppState>) -> Result<(), String> {
    let catalogue = load_catalogue()?;
    let model = catalogue
        .iter()
        .find(|m| m.id == model_id)
        .ok_or_else(|| format!("unknown model: {model_id}"))?;

    if model.id == active_family(&state)? {
        return Err(
            "The active model can't be deleted. Switch to another model first.".to_string(),
        );
    }

    let folder = Path::new(&model.image_model)
        .parent()
        .ok_or("invalid model path")?;
    let dir = state.models_dir.join(folder);

    for file in &model.download.files {
        for name in [file.path.clone(), format!("{}.part", file.path)] {
            let path = dir.join(&name);
            if path.exists() {
                fs::remove_file(&path).map_err(|e| format!("failed to delete {name}: {e}"))?;
            }
        }
    }

    let _ = fs::remove_dir(&dir);

    Ok(())
}
