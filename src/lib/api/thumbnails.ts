import { invoke } from '@tauri-apps/api/core';

export async function getThumbnails(paths: string[]): Promise<string[]> {
    return await invoke("get_thumbnails", { paths });
}

export async function regenerateThumbnails(size: number): Promise<void> {
    await invoke("regenerate_thumbnails", { size });
}