use crate::config::STARTING_PADDING;
use crate::models::models::ModelInfo;
use instant_clip_tokenizer::Tokenizer;
use ort::session::Session;
use ort::value::Tensor;

/// Encodes text into an embedding using the ONNX text encoder for the given model.
///
/// The padding length and inputs come from the model's catalogue entry, so CLIP
/// (which takes an attention mask) and MobileCLIP (which doesn't) both work.
///
/// Returns an empty `Vec` if tensor creation or inference fails. Callers must check for that.
///
/// # Arguments
/// * `query` - The text to encode.
/// * `tokenizer` - The tokenizer used to encode the text.
/// * `session` - The ONNX session for the text encoder.
/// * `info` - The catalogue entry for the active model.
///
/// # Returns
/// * Vec<f32> - The text embedding, or an empty vector on failure.
pub(super) fn encode_text(
    query: &str,
    tokenizer: &Tokenizer,
    session: &mut Session,
    info: &ModelInfo,
) -> Vec<f32> {
    let context = info.context_length;

    // CLIP expects the text wrapped in start and end tokens.
    let mut tokens = vec![tokenizer.start_of_text()];
    tokenizer.encode(query, &mut tokens);
    tokens.push(tokenizer.end_of_text());

    // Padding slots stay 0. The attention mask marks real tokens with 1 so the model ignores padding.
    // Tokens past the context length are dropped, which also drops the end token on very long input.
    let mut input_ids = vec![STARTING_PADDING; context];
    let mut attention_mask = vec![STARTING_PADDING; context];
    for (i, token) in tokens.iter().take(context).enumerate() {
        input_ids[i] = token.to_u16() as i64;
        attention_mask[i] = 1;
    }

    let ids_tensor =
        match Tensor::<i64>::from_array(([1usize, context], input_ids.into_boxed_slice())) {
            Ok(tensor) => tensor,
            Err(e) => {
                eprintln!("Failed to create input tensor: {:?}", e);
                return vec![];
            }
        };

    let takes_mask = info.text_inputs.iter().any(|name| name == "attention_mask");

    let outputs = if takes_mask {
        let mask_tensor =
            match Tensor::<i64>::from_array(([1usize, context], attention_mask.into_boxed_slice()))
            {
                Ok(tensor) => tensor,
                Err(e) => {
                    eprintln!("Failed to create attention mask tensor: {:?}", e);
                    return vec![];
                }
            };
        session.run(ort::inputs![ids_tensor, mask_tensor])
    } else {
        session.run(ort::inputs![ids_tensor])
    };

    let outputs = match outputs {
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
