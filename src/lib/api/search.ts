import { invoke } from '@tauri-apps/api/core';

export async function search(query: string): Promise<string[]> {
    return await invoke("search", { query });
}