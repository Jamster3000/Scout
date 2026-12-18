import {invoke} from '@tauri-apps/api/core';
import {refreshIndexedCount} from "$lib/appService";

export async function indexDirectory(path: string, notifyOnComplete: boolean): Promise<void> {
    await invoke("index_directory", { path, notifyOnComplete });
    await refreshIndexedCount();
}