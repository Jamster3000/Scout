import {invoke} from '@tauri-apps/api/core';
import type {AppSettings} from "#lib/types/settings.ts";

export async function getSettings(): Promise<AppSettings> {
    return await invoke("get_settings");
}

export async function setSettings(key: string, value: string): Promise<void> {
    await invoke("set_setting", { key, value });
}