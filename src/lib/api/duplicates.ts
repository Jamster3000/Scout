import {invoke} from '@tauri-apps/api/core';
import {refreshIndexedCount} from "$lib/appService";

export async function getDuplicates(): Promise<string[][]> {
    return await invoke("find_duplicates");
}

export async function removeDuplicates(mode: string): Promise<number> {
    let remove_duplicates: number = await invoke("remove_duplicates", { mode });
    await refreshIndexedCount();

    return remove_duplicates;
}