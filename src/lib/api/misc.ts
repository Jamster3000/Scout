import {invoke} from '@tauri-apps/api/core';
import type {Model} from "#lib/types/model.ts";
import type {ScoredHit} from "#lib/types/search.ts";

export async function findSimilar(path: string): Promise<ScoredHit[]> {
    return await invoke("find_similar", { path });
}

export async function markFeedback(path: string, signal: number, query: string): Promise<void> {
    await invoke("mark_feedback", { path, signal, query });
}

export async function getAvailableModels(): Promise<Model[]> {
    return await invoke<Model[]>("get_available_models");
}

export async function reloadModels(): Promise<void> {
    await invoke("reload_model");
}