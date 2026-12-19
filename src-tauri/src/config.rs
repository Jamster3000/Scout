//! This module serves as a configuration handler for values that aren't required to be changed by the user.
//!
//! Provides all the constant variables for a developer to tweak and change.

//Database
pub const DATABASE_FILE_NAME: &str = "scout.db";

// Duplicate configuration
pub const DUPLICATE_THRESHOLD: f32 = 0.99; //threshold to determine what is and isn't a duplicate

// watcher
pub static EXTENSIONS: &[&str] = &[
    "jpg", "jpeg", "png", "webp", "bmp", "JPG", "JPEG", "PNG", "WEBP", "BMP",
]; //image extensions to watch for.
pub const DEBOUNCE_TIME: u64 = 2; // How long to wait before processing new files

// search
/// The context length of the CLIP text encoder. The ONNX model was exported with a
/// fixed input shape of this length, so every query must be padded or truncated to it.
pub const CONTEXT_LENGTH_TOKENS: usize = 77;
pub const STARTING_PADDING: i64 = 0;
pub const DEFAULT_MODEL_FAMILY: &str = "CLIP ViT-B-16"; // Model family used when the `settings` table has no `model_family` entry.
pub const WEIGHT_FACTOR_NEGATIVE_TERMS: f32 = 0.5; // Weight applied to each negative term when subtracting it from the query embedding.
pub const FEEDBACK_BOOST: f32 = 1.2; // Score multiplier for images the user marked as good for this query.

// indexing
pub const QUATER_DIM_SCALING: usize = 1344;
pub const HALF_DIM_SCALING: usize = 672;
pub const BATCH_SIZE: usize = 1; //Anything above 1 didn't really provide a smaller wall time
pub const CHANNEL_BUFFER: usize = 32; // The number of images to buffer in the channel before processing.
pub const COMMIT_INTERVAL: usize = 500; // The number of images to process before committing to the database.
pub const ALL_IMAGE_EXTENSIONS: &[&str] = &[
    "jpg", "jpeg", "png", "webp", "tiff", "bmp", "avif", "heic", "heif", "dds", "exr", "ff", "hrd",
    "ico", "pnm", "qoi", "tga", "jxl", "svg",
];
pub const DIR_WALK_DEPTH: usize = 2; // The maximum depth to walk when indexing directories.
pub const DIR_COUNT_CONDITION: usize = 4; // Num of directories that chooses between two different walkers
pub const FILE_COUNT_CONDITION: usize = 40; // Num of files that chooses between two different walkers
pub const IMAGE_SIZE: usize = 224; // The size of the image to resize to for the model.
pub const JPEG_QUALITY: u8 = 60; // The quality of the JPEG to encode to for the model.
