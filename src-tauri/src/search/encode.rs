use crate::config::STARTING_PADDING;
use crate::models::models::ModelInfo;
use ort::session::Session;
use ort::value::Tensor;
use tokenizers::Tokenizer;

/// Encodes text into an embedding using the ONNX text encoder for the given model.
///
/// The tokenizer comes from the active model, so it adds that model's own start and end tokens.
/// Inputs are padded or truncated to the model's context length. The attention mask is only sent
/// to models whose catalogue entry lists it in 'text_inputs'.
///
/// Returns an empty `Vec` if tokenising, tensor creation or inference fails. Callers must check for that.
///
/// # Arguments
/// * `query` - The text to encode.
/// * `tokenizer` - The tokenizer for the active model.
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

    let encoding = match tokenizer.encode(query, true) {
        Ok(encoding) => encoding,
        Err(e) => {
            eprintln!("Failed to tokenize query: {e}");
            return vec![];
        }
    };

    // Padding slots stay 0. The attention mask marks real tokens with 1 so the model ignores padding.
    // Tokens past the context length are dropped.
    let mut input_ids = vec![STARTING_PADDING; context];
    let mut attention_mask = vec![STARTING_PADDING; context];
    for (i, (&id, &mask)) in encoding
        .get_ids()
        .iter()
        .zip(encoding.get_attention_mask())
        .take(context)
        .enumerate()
    {
        input_ids[i] = id as i64;
        attention_mask[i] = mask as i64;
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
