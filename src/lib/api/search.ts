import {invoke} from '@tauri-apps/api/core';
import type {ScoredHit} from "#lib/types/search.ts";

export async function search(query: string): Promise<ScoredHit[]> {
    return await invoke("search", { query });
}