import * as api from "$lib/api/index";
import {appStore} from "$lib/stores/appStore";
import {appSettings} from "$lib/stores/settingsStore";

export async function refreshIndexedCount() {
    try {
        const count = await api.getIndexedCount();
        appStore.update(s => ({...s, count}));
    } catch (e) {
        console.error("Failed to get indexed count: ", e);
    }
}

export async function refreshSettings() {
    try {
        const settings = await api.getSettings();
        appSettings.set(settings);
    } catch (e) {
        console.error("Failed to get settings: ", e);
    }
}

export async function initApp() {
    await Promise.all([
        refreshSettings(),
        refreshIndexedCount(),
    ]);
}