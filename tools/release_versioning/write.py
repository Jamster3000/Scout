import os
import re

from config import package_path, cargo_path, tauri_path

PACKAGE_PATTERN = re.compile(r'("version"\s*:\s*")([^"]+)(")')
TAURI_PATTERN = re.compile(r'("version"\s*:\s*")([^"]+)(")')
CARGO_PATTERN = re.compile(r'^(version\s*=\s*")([^"]+)(")', re.MULTILINE)

def replace_version(text: str, pattern: re.Pattern, version: str, name: str) -> str:
    new_text, count = pattern.subn(lambda m: m.group(1) + version + m.group(3), text, count=1)

    if count != 1:
        raise ValueError(f"No version field found in {name}")

    return new_text

def write_version_to_file(package: str, cargo: str, tauri: str, version: str):
    package_file_name = os.path.basename(package_path)
    cargo_file_name = os.path.basename(cargo_path)
    tauri_file_name = os.path.basename(tauri_path)

    new_package = replace_version(package, PACKAGE_PATTERN, version, package_file_name)
    new_cargo = replace_version(cargo, CARGO_PATTERN, version, cargo_file_name)
    new_tauri = replace_version(tauri, TAURI_PATTERN, version, tauri_file_name)

    try:
        for path, text in ((package_path, new_package), (cargo_path, new_cargo), (tauri_path, new_tauri)):
            with open(path, "w", encoding="utf-8", newline="") as f:
                f.write(text)
        return True
    except Exception as e:
        return e
