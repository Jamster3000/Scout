import {invoke} from '@tauri-apps/api/core';
import type {Folder} from "$types/folder"
import {refreshIndexedCount} from "$lib/appService";

export async function setFolderAutoIndex(path: string, autoIndex: boolean): Promise<void> {
    await invoke("set_folder_auto_index", { path, autoIndex });
}

export async function deleteFolderFromSystem(path: string): Promise<number> {
    let delete_folder: number = await invoke("delete_folder_from_system", { path });
    await refreshIndexedCount();

    return delete_folder;
}

export async function unindexFolder(path: string): Promise<number> {
    let unindex: number = await invoke("unindex_folder", { path });
    await refreshIndexedCount();

    return unindex;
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

export async function getWatchedFolders(): Promise<Folder[]> {
    const rows = await invoke<[string, boolean][]>("get_watched_folders");
    return rows.map(([path, auto_index]) => ({
        path,
        auto_index,
        image_count: null,
        last_indexed: null,
        last_image_path: null,
    }));
}