import {invoke} from '@tauri-apps/api/core';
import {refreshIndexedCount} from "$lib/appService";
import type {Folder} from "$lib/types/folder";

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

export async function getFolderStats(): Promise<Folder[]> {
    return await invoke<Folder[]>("get_folder_stats");
}