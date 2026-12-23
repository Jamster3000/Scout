import numpy as np
import onnxruntime

def verify(encoded_image_path: str, encoded_text_path: str):
    print("Verifying...")

    # Run the encoded image model to check it works
    image_session = onnxruntime.InferenceSession(encoded_image_path)
    image_out = image_session.run(None, {
        "pixel_values": np.zeros((1,3, 224, 224), dtype=np.float32)
    })
    print(f"Image embedding shape: {image_out[0].shape}")

    # Run the encoded text model to check it works
    text_session = onnxruntime.InferenceSession(encoded_text_path)
    text_out = text_session.run(None, {
        "input_ids": np.zeros((1, 77), dtype=np.int64),
        "attention_mask": np.ones((1, 77), dtype=np.int64),
    })
    print(f"Text embedding shape: {text_out[0].shape}")