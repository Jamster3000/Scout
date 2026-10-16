import { invoke } from '@tauri-apps/api/core';

export async function indexDirectory(path: string, notifyOnComplete: boolean): Promise<void> {
    await invoke("index_directory", { path, notifyOnComplete });
}