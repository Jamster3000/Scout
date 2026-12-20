import * as api from "$lib/api/index";
import {appStore} from "$lib/stores/appStore";
import {loadSettings} from "$lib/stores/settingsStore";

export async function refreshIndexedCount() {
    try {
        const count = await api.getIndexedCount();
        appStore.update(s => ({...s, count}));
    } catch (e) {
        console.error("Failed to get indexed count: ", e);
    }
}

export async function initApp() {
    await Promise.all([
        loadSettings(),
        refreshIndexedCount(),
    ]);
}