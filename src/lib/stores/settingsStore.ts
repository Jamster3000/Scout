import {get, writable} from "svelte/store"
import * as api from "#lib/api/index.ts";
import type {AppSettings, SettingCategory, SettingDef} from "#lib/types/settings.ts";
import schema from "../../../src-tauri/data/settings.json";

export const settingDefs: SettingDef[] = schema.settings as SettingDef[];
export const settingCategories: SettingCategory[] = schema.categories as SettingCategory[];

const defaults: AppSettings = Object.fromEntries(
    settingDefs.map((def) => [def.key, def.default]),
);

export const appSettings = writable<AppSettings>({...defaults});

let loaded = false;

export async function loadSettings(): Promise<void> {
    if (loaded) return;

    const values = await api.getSettings();
    appSettings.set({...defaults, ...values});
    loaded = true;
}

export async function saveSetting(key: string, value: string): Promise<void> {
    await api.setSettings(key, value);
    appSettings.update((s) => ({...s, [key]: value}));
}

export function getSetting(key: string): string {
    return get(appSettings)[key] ?? defaults[key] ?? "";
}