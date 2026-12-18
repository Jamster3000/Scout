import * as api from "$lib/api/index";
import {appStore} from "$lib/stores/appStore";

export async function refreshIndexedCount() {
    try {
        const count = await api.getIndexedCount();
        appStore.update(s => ({ ...s, count}));
    } catch (e) {
        console.error("Failed to get indexed count: ", e);
    }
}

export async function initApp() {
    await refreshIndexedCount();

    //TODO: loading settings, collections or anything else that should initialise on app start can go here.
}