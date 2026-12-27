from config import package_path, cargo_path, tauri_path

class ReadFiles:
    def __init__(self):
        self.package_file = self.read_file(package_path)
        self.cargo_file = self.read_file(cargo_path)
        self.tauri_file = self.read_file(tauri_path)

    @staticmethod
    def read_file(file: str) -> str | None:
        try:
            with open(file, "r", encoding="utf-8") as f:
                return f.read()
        except FileNotFoundError:
            raise FileNotFoundError(f"Can't find file: '{file}'") from None

    def get_read_files(self):
        return self.package_file, self.cargo_file, self.tauri_file