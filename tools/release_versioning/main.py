from config import package_path, cargo_path, tauri_path
from read import ReadFiles
from versions import get_version_from_file, check_and_suggest_correct_version, check_version_correct
from write import write_version_to_file

def main():
    # read files
    package, cargo, tauri = ReadFiles().get_read_files()

    # find the first version numbers from each file
    package_version = get_version_from_file(package_path, package)
    cargo_version = get_version_from_file(cargo_path, cargo)
    tauri_version = get_version_from_file(tauri_path, tauri)

    # check that all versions are correct and matching
    latest_version = check_and_suggest_correct_version(package_version, cargo_version, tauri_version)

    print(f"Current local version: {latest_version}")
    flag = True
    while flag is True:
        version_input = input("What version to update to: ")

        check_version = check_version_correct(version_input)

        if check_version is True:
            successful_write = write_version_to_file(package, cargo, tauri, version_input)

            if successful_write is True:
                print("Written version to files successfully.")
            else:
                print(successful_write)
            flag = False
        else:
            print("\nVersion invalid. Please try again")

if __name__ == '__main__':
    main()