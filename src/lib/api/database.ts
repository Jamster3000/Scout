import {invoke} from '@tauri-apps/api/core';
import {refreshIndexedCount} from "$lib/appService";

export async function clearDatabase(): Promise<void> {
    await invoke("clear_database");
    await refreshIndexedCount();
}

export async function getIndexedCount(): Promise<number> {
    return await invoke("get_indexed_count");
}

export async function deleteFromDb(path: string | null): Promise<void> {
    if (path) {
        await invoke("delete_from_db", { path });
        await refreshIndexedCount();
    }
}

export async function deleteFromSystem(path: string | null): Promise<void> {
    if (path) {
        await invoke("delete_from_system", { path });
        await refreshIndexedCount();
    }
}

export async function openPath(path: string): Promise<void> {
    await invoke("open_path", { path });
}