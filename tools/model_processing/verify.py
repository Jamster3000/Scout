import numpy as np
import onnxruntime

def make_feed(session, batch=1, rng=None):
    """Build inputs matching a model's declared inputs. Random values if rng is given."""
    feed = {}
    for inp in session.get_inputs():
        shape = [d if isinstance(d, int) else batch for d in inp.shape]
        if inp.name == "pixel_values":
            data = rng.standard_normal(shape).astype(np.float32) if rng else np.zeros(shape, dtype=np.float32)
        elif inp.name == "input_ids":
            data = rng.integers(0, 49408, shape).astype(np.int64) if rng else np.zeros(shape, dtype=np.int64)
        elif inp.name == "attention_mask":
            data = np.ones(shape, dtype=np.int64)
        else:
            raise ValueError(f"Unexpected model input: {inp.name}")
        feed[inp.name] = data
    return feed

def verify(encoded_image_path: str, encoded_text_path: str):
    print("Verifying...")

    # Run the encoded image model to check it works
    image_session = onnxruntime.InferenceSession(encoded_image_path)
    image_out = image_session.run(None, make_feed(image_session))
    print(f"Image embedding shape: {image_out[0].shape}")

    # Run the encoded text model to check it works
    text_session = onnxruntime.InferenceSession(encoded_text_path)
    text_out = text_session.run(None, make_feed(text_session))
    print(f"Text embedding shape: {text_out[0].shape}")