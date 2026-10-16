import { invoke } from '@tauri-apps/api/core';

export async function getSettings(): Promise<any> {
    return await invoke("get_settings");
}

export async function setSettings(key: string, value: string): Promise<void> {
    await invoke("set_setting", { key, value });
}