import { invoke } from '@tauri-apps/api/core';

export async function setFolderAutoIndex(path: string, autoIndex: boolean): Promise<void> {
    await invoke("set_folder_auto_index", { path, autoIndex });
}

export async function deleteFolderFromSystem(path: string): Promise<void> {
    await invoke("delete_folder_from_system", { path });
}

export async function unindexFolder(path: string): Promise<void> {
    await invoke("unindex_folder", { path });
}

export async function saveFolder(path: string, autoIndex: boolean): Promise<void> {
    await invoke("save_folder", { path, autoIndex });
}

export async function showInFolder(path: string): Promise<void> {
    await invoke("show_in_folder", { path });
}

export async function getFolderStats(): Promise<{ totalFolders: number; totalImages: number }> {
    return await invoke("get_folder_stats");
}