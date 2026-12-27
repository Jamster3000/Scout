import {check, type Update} from '@tauri-apps/plugin-updater';

let dismissedVersion: string | null = null;

export async function findUpdate(): Promise<Update | null> {
    try {
        const update = await check();
        if (!update || update.version === dismissedVersion) return null;
        return update;
    } catch (e) {
        console.error('Update check failed:', e);
        return null;
    }
}

export function dismissUpdate(version: string) {
    dismissedVersion = version;
}