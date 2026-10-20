import {invoke} from '@tauri-apps/api/core';
import type {ScoredHit} from "$types/search";

export async function search(query: string): Promise<ScoredHit[]> {
    return await invoke("search", { query });
}