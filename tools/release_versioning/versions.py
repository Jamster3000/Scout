import json
import os
import re
import urllib.request
from packaging.version import Version, InvalidVersion

from config import GITHUB_URL


def get_version_from_file(filename: str, text: str) -> str:
    try:
        version = re.search(r"(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)(?:-((?:0|[1-9]\d*|\d*[a-zA-Z-][0-9a-zA-Z-]*)(?:\.(?:0|[1-9]\d*|\d*[a-zA-Z-][0-9a-zA-Z-]*))*))?(?:\+([0-9a-zA-Z-]+(?:\.[0-9a-zA-Z-]+)*))?", text)
        version_number = version.group()

        return version_number
    except AttributeError:
        filename = os.path.basename(filename)
        return f"No version found for '{filename}'"

def check_version_conflicts(package: str, cargo: str, tauri: str) -> int | None:
    if package == cargo == tauri:
        return None   # no conflict
    if package == cargo:
        return 2      # tauri is different
    if package == tauri:
        return 1      # cargo is different
    if package == tauri:
        return 0      # package is different
    return -1         # all three differ, no way to tell which is wrong

def check_and_suggest_correct_version(package: str, cargo: str, tauri: str):
    checks = check_version_conflicts(package, cargo, tauri)

    if checks is None: # all three versions are the same
        return package

    request = urllib.request.Request(GITHUB_URL, headers={"Accept": "application/vnd.github+json"})

    with urllib.request.urlopen(request, timeout=10) as response:
        data = json.load(response)

    latest_version = data["tag_name"].removeprefix("v")

    report_versions(latest_version, package, cargo, tauri)
    return latest_version

def bump_version(version: str) -> dict[str, str]:
    major, minor, patch = (int(part) for part in version.split("."))

    return {
        "patch": f"{major}.{minor}.{patch + 1}",
        "minor": f"{major}.{minor + 1}.0",
        "major": f"{major + 1}.0.0",
    }

def report_versions(latest_version: str, package: str, cargo: str, tauri: str):
    files = {"package.json": package, "Cargo.toml": cargo, "tauri.conf.json": tauri}

    print(f"Latest public release: {latest_version}")
    for name, version in files.items():
        print(f"  {name}: {version}")

    if package == cargo == tauri:
        print("\nAll three files agree.")
    else:
        if package == cargo:
            wrong = "tauri.conf.json"
        elif package == tauri:
            wrong = "Cargo.toml"
        elif cargo == tauri:
            wrong = "package.json"
        else:
            wrong = None

        if wrong:
            print(f"\nWrong version: {wrong} ({files[wrong]})")
        else:
            print("\nAll three files differ, so none can be trusted yet.")

    print("\nSuggested next versions:")
    for part, version in bump_version(latest_version).items():
        print(f"  {part}: {version}")

    print("\n"*4)

def check_version_correct(version: str):
    try:
        Version(version)
        return True
    except InvalidVersion:
        return False