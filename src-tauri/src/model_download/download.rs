use crate::config::CHUNK_SIZE;
use crate::models::models::{Download, DownloadFile};
use sha2::{Digest, Sha256};
use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::Path;

pub fn download_file(
    download: &Download,
    file: &DownloadFile,
    dest_dir: &Path,
    on_progress: &mut dyn FnMut(u64, u64),
) -> Result<(), String> {
    fs::create_dir_all(dest_dir).map_err(|e| e.to_string())?;

    let final_path = dest_dir.join(&file.path);
    let part_path = dest_dir.join(format!("{}.part", file.path));
    let url = format!(
        "https://huggingface.co/{}/resolve/{}/{}",
        download.repo, download.revision, file.path
    );

    let result = fetch_and_verify(&url, &part_path, file, on_progress);

    if let Err(e) = result {
        let _ = fs::remove_file(&part_path);
        return Err(e);
    }

    if final_path.exists() {
        fs::remove_file(&final_path).map_err(|e| e.to_string())?;
    }
    fs::rename(&part_path, &final_path).map_err(|e| e.to_string())?;

    Ok(())
}

fn fetch_and_verify(
    url: &str,
    part_path: &Path,
    file: &DownloadFile,
    on_progress: &mut dyn FnMut(u64, u64),
) -> Result<(), String> {
    let mut response = reqwest::blocking::get(url).map_err(|e| format!("request failed: {e}"))?;

    if !response.status().is_success() {
        return Err(format!(
            "download failed for {}: HTTP {}",
            file.path,
            response.status()
        ));
    }

    let mut out = File::create(part_path).map_err(|e| e.to_string())?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; CHUNK_SIZE];
    let mut downloaded: u64 = 0;

    loop {
        let n = response.read(&mut buf).map_err(|e| e.to_string())?;
        if n == 0 {
            break;
        }

        out.write_all(&buf[..n]).map_err(|e| e.to_string())?;
        hasher.update(&buf[..n]);
        downloaded += n as u64;
        on_progress(downloaded, file.size);
    }

    out.sync_all().map_err(|e| e.to_string())?;

    if downloaded != file.size {
        return Err(format!(
            "{} size mismatch: expected {} bytes, got {}",
            file.path, file.size, downloaded
        ));
    }

    let actual: String = hasher
        .finalize()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();

    if actual != file.sha256 {
        return Err(format!("{} failed SHA-256 check", file.path));
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    // cargo test download_tokenizer -- --ignored --nocapture
    #[test]
    #[ignore]
    fn download_tokenizer() {
        let download = Download {
            repo: "jamster3000/clip-vit-b-16".to_string(),
            revision: "1044928b894248eec1ef1bab77d46a61f67e5ef2".to_string(),
            files: vec![],
        };
        let file = DownloadFile {
            path: "tokenizer.json".to_string(),
            size: 3642073,
            sha256: "6d9109cc838977f3ca94a379eec36aecc7c807e1785cd729660ca2fc0171fb35".to_string(),
        };
        let dest = std::env::temp_dir().join("scout_download_test");
        let _ = fs::remove_dir_all(&dest);

        let mut last_pct = 0;
        download_file(&download, &file, &dest, &mut |done, total| {
            let pct = done * 100 / total;
            if pct / 25 != last_pct / 25 {
                println!("{pct}%");
            }
            last_pct = pct;
        })
        .expect("download failed");

        assert!(dest.join("tokenizer.json").exists());
        assert!(!dest.join("tokenizer.json.part").exists());
        println!("Saved to {}", dest.display());
    }
}
