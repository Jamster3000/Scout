import { invoke } from '@tauri-apps/api/core';
import type { Model } from "$modelStore";

export async function findSimilar(path: string): Promise<string[]> {
    return await invoke("find_similar", { path });
}

export async function markFeedback(path: string, signal: number): Promise<void> {
    await invoke("mark_feedback", { path, signal });
}

export async function getAvailableModels(): Promise<Model[]> {
    return await invoke<Model[]>("get_available_models");
}

export async function reloadModels(): Promise<void> {
    await invoke("reload_models");
}