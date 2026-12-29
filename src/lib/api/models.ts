import {invoke} from '@tauri-apps/api/core';

export type ModelStatus = {
    id: string;
    name: string;
    description: string;
    trade_offs: string;
    installed: boolean;
    active: boolean;
    size_bytes: number;
};

export async function getModelStatus(): Promise<ModelStatus[]> {
    return await invoke<ModelStatus[]>("get_model_status");
}

export async function startModelDownload(modelId: string): Promise<void> {
    await invoke("start_model_download", { modelId });
}

export async function deleteModel(modelId: string): Promise<void> {
    await invoke("delete_model", { modelId });
}