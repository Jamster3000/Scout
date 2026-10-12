# Scout
**Artificial Intelligence powered Visual search for local image library**

Scout uses Advanced AI (CLIP embeddings) to let you search through your images using natural language (keywords/tags). No manual tags or organization. Just index a folder of images into the application and search a keyword to see the images in the folder appear from most relevant to the search.

Originally, this was build for local battlemap collections for my Dungeons & Dragons games. This was something I needed with other 10K of battlemap images and no possible way to easily and quickly find exactly what I want in it. Scout works virtually with any image collection: photos, game assets, design resources, and more.

---

# Features
## Search
- **Filename Matching**: Combines AI with traditional keyword search
- **Dynamic search**: see results update as you type
- **Learning system**: correct/incorrect train search accuracy.
- **Search concepts**: Search for concepts and image properties. For example "red" will show you images that are red.

## Image Management
- **Drag and drop Indexing**: Drop folders or files to index instantly
- **Multi-folder support**: index any number of folders from anywhere on your system or connected storage.
- **Folder Manager**: View, refresh or remove indexed folders and associated images.
- **Smart Deduplication**: Automatically skip already indexed images
- **Deletion protection**: Remove images from the index without deleting them from your device.

## Learning system
- **Correct/Incorrect**: Right click on any image in search results to mark as correct or incorrect. This trains Scout to understand when an image result on a search is/n't applicable.
- **Note**: This is not training AI, this purely nudges numbers when searching so that incorrect images are less likely to appear in search results and vice versa for correct images.

## User interface
- **Thumbnail Caching**: Fast browsing with JPEG thumbnails
- **Multi-select** - select multiple images with `Ctrl+click` allowing for bulk actions.
- **Theme**: Uses system theme for dark/light mode.
- **Preview image**: left click on image in search results to open in default operating system's image viewer.

# How it works
Scout uses CLIP (Contrastive Language-Image Pre-training), an AI model from OpenAI that understands the relationship between images and text.

## The process:
1. **Indexing**: Scout processes each image through CLIP, creating a embedding.
2. **Storage**: Embeddings are stored locally along with image paths.
3. **Search**: Your text query is converted to an embedding.
4. **Matching**: Scout finds images with similar embeddings using Cosine Similarity.
5. **Ranking**: Results are sorted by relevance.

# System Requirements
## Minimum Requirements (for small collections <5K images)
- **OS**: Windows 11 (64-bit)
- **RAM**: 4GB
- **CPU**: Intel i3 / AMD Ryzen 3 (duel-core)
- **Storage**: 2GB free + image storage

## Recommended (10K-50K images)
- **OS**: Windows 11 (64-bit)
- **RAM**: 8GB
- **CPU**: Intel i5 / AMD Ryzen 5
- **Storage**: SSD with 5GB+ free + image storage

## Heavy use (50K+ images)
- **OS**: Windows 11 (64-bit)
- **RAM**: 16GB+
- **CPU**: Intel i7 / AMD Ryzen 7
- **Storage**: SSD with 10GB+ free + image storage
- **GPU**: NVIDIA GPU with CUDA for faster indexing

# Installation
## Prerequisites
- **Windows** 11 (64-bit)
- **Rust** (stable toolchain, installed via [rustup](https://rustup.rs))
- **Node.js** LTS, for the Svelte frontend

### Quick Install

1. **Clone the repository**
```bash
git clone https://github.com/Jamster3000/scout.git
cd scout
```

2. **Install dependencies**
```bash
npm install
```

3. **Models**
Due to the size of the models, they are not included in the repository.

Please download the models from `https://drive.google.com/drive/folders/1tN9jEgmk-rwcC9kQQmXK8oiiCG2GhAhg?usp=sharing` and place the entire `models` folder in the root of the Scout directory (alongside `/src` and `README.md`.

## Quick Start

### 1. Launch Scout
Run `npm run tauri dev`

### 2. Index Your Images
- Click **"Index Images"** -> Select folder
- Or **drag & drop** folders directly into Scout
- Progress shown with progress bar and notification.

### 3. Search
Type what you're looking for:
- "forest clearing with sunlight"
- "red sports car front view"
- "cute cat sleeping"

### 4. Refine Results
- **Correct**: Mark as correct (improves future searches)
- **Incorrect**: Mark as incorrect (hides from results)
- **Right-click**: Context menu (open, delete, etc.)

# Contributing
Contributions are welcome! Please feel free to submit a Pull Request.

# License
This project is licensed under the Apache License, Version 2.0. See the [LICENSE](LICENSE) file for details.