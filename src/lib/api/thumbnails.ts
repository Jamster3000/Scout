import {invoke} from '@tauri-apps/api/core';
import {refreshIndexedCount} from "$lib/appService";

export async function getThumbnails(
    paths: string[],
): Promise<[string, number[], number[] | null][]> {
    return await invoke("get_thumbnails", { paths });
}

export async function regenerateThumbnails(size: number): Promise<void> {
    let regenerate: void = await invoke("regenerate_thumbnails", { size });
    await refreshIndexedCount();

    return regenerate;
}