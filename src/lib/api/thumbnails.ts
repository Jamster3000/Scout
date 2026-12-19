import {invoke} from '@tauri-apps/api/core';

export async function getThumbnails(
    paths: string[],
): Promise<[string, number[], number[] | null][]> {
    return await invoke("get_thumbnails", { paths });
}

export async function regenerateThumbnails(size: number): Promise<void> {
    return await invoke("regenerate_thumbnails", { size });
}