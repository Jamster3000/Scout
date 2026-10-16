import { invoke } from '@tauri-apps/api/core';

export async function getDuplicates(): Promise<string[][]> {
    return await invoke("get_duplicates");
}

export async function removeDuplicates(mode: string): Promise<number> {
    return await invoke("remove_duplicates", { mode });
}