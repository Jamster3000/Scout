use crate::commands::misc::resolve_model;
use crate::database::settings as db_settings;
use crate::models::state::AppState;
use ort::session::Session;
use std::path::Path;
use tokenizers::Tokenizer;

pub const NO_MODEL: &str = "No model installed yet. Download one first.";

/// Loads the tokenizer for a model family from its catalogue entry.
///
/// # Arguments
/// * `models_dir` - The folder that holds the exported models.
/// * `family` - The model family, such as "MetaCLIP2". Unknown families fall back to CLIP.
///
/// # Returns
/// * `Ok(Tokenizer)` - The tokenizer loaded from the model's tokenizer.json.
/// * `Err(String)` - A message if the file is missing or invalid.
pub fn load_tokenizer(models_dir: &Path, family: &str) -> Result<Tokenizer, String> {
    let info = resolve_model(family);
    let path = models_dir.join(info.tokenizer.replace("/", std::path::MAIN_SEPARATOR_STR));
    Tokenizer::from_file(&path)
        .map_err(|e| format!("failed to load tokenizer {}: {e}", path.display()))
}

pub fn load_models(state: &AppState) -> Result<(), String> {
    let image_rel = db_settings::get_setting(state, "image_model");
    let text_rel = db_settings::get_setting(state, "text_model");
    let family = db_settings::get_setting(state, "model_family");

    #[cfg(any(target_os = "windows", target_os = "linux"))]
    let providers = vec![ort::ep::CUDA::default().build()];
    #[cfg(target_os = "macos")]
    let providers = vec![ort::ep::CoreML::default().build()];
    #[cfg(not(any(target_os = "windows", target_os = "linux", target_os = "macos")))]
    let providers = Vec::new();

    let build = |rel: &str| -> Result<Session, String> {
        let path = state
            .models_dir
            .join(rel.replace('/', std::path::MAIN_SEPARATOR_STR));
        let shown = path.display().to_string();
        Session::builder(&state.ort_env)
            .map_err(|e| e.to_string())?
            .with_execution_providers(&providers)
            .map_err(|e| e.to_string())?
            .commit_from_file(path)
            .map_err(|e| format!("failed to load {shown}: {e}"))
    };

    let image = build(&image_rel)?;
    let text = build(&text_rel)?;
    let tokenizer = load_tokenizer(&state.models_dir, &family)?;

    *state.image_session.lock().map_err(|e| e.to_string())? = Some(image);
    *state.text_session.lock().map_err(|e| e.to_string())? = Some(text);
    *state.tokenizer.lock().map_err(|e| e.to_string())? = Some(tokenizer);
    Ok(())
}
