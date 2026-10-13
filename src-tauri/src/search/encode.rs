use instant_clip_tokenizer::Tokenizer;
use ort::session::Session;
use ort::value::Tensor;

/// The context length of the CLIP text encoder. The ONNX model was exported with a
/// fixed input shape of this length, so every query must be padded or truncated to it.
const CONTEXT_LENGTH_TOKENS: usize = 77;

/// Loads the CLIP tokenizer.
///
/// # Returns
/// * Tokenizer - A ready-to-use CLIP tokenizer.
pub fn load_tokenizer() -> Tokenizer {
    Tokenizer::new()
}

/// Encodes text into a CLIP text embedding using the ONNX text encoder.
///
/// Returns an empty `Vec` if tensor creation or inference fails. Callers must check for that.
///
/// # Arguments
/// * `query` - A string slice representing the text to encode.
/// * `tokenizer` - A reference to the Tokenizer used for encoding the text.
/// * `session` - A mutable reference to the ONNX Session used for running the model.
///
/// # Returns
/// * Vec<f32> - The text embedding, or an empty vector on failure.
pub(super) fn encode_text(query: &str, tokenizer: &Tokenizer, session: &mut Session) -> Vec<f32> {
    // CLIP expects the text wrapped in start and end tokens.
    let mut tokens = vec![tokenizer.start_of_text()];
    tokenizer.encode(query, &mut tokens);
    tokens.push(tokenizer.end_of_text());

    // Padding slots stay 0. The attention mask marks real tokens with 1, so the model ignores padding.
    // Tokens past the context length are dropped, which also drops the end token on very long input.
    let mut input_ids = vec![0i64; CONTEXT_LENGTH_TOKENS];
    let mut attention_mask = vec![0i64; CONTEXT_LENGTH_TOKENS];
    for (i, token) in tokens.iter().take(CONTEXT_LENGTH_TOKENS).enumerate() {
        input_ids[i] = token.to_u16() as i64;
        attention_mask[i] = 1;
    }

    let ids_tensor = match Tensor::<i64>::from_array(([1usize, CONTEXT_LENGTH_TOKENS], input_ids.into_boxed_slice())) {
        Ok(tensor) => tensor,
        Err(e) => {
            eprintln!("Failed to create input tensor: {:?}", e);
            return vec![];
        }
    };

    let mask_tensor = match Tensor::<i64>::from_array(([1usize, CONTEXT_LENGTH_TOKENS], attention_mask.into_boxed_slice())) {
        Ok(tensor) => tensor,
        Err(e) => {
            eprintln!("Failed to create attention mask tensor: {:?}", e);
            return vec![];
        }
    };

    let outputs = match session.run(ort::inputs![ids_tensor, mask_tensor]) {
        Ok(outputs) => outputs,
        Err(e) => {
            eprintln!("Failed to run text encoder: {:?}", e);
            return vec![];
        }
    };

    match outputs[0].try_extract_tensor::<f32>() {
        Ok((_, embedding)) => embedding.to_vec(),
        Err(e) => {
            eprintln!("Failed to extract text embedding: {:?}", e);
            vec![]
        }
    }
}