import {writable} from 'svelte/store';

export interface AppStore {
    status: string;
    count: number;
    indexing: boolean;
    indexDone: number;
    indexTotal: number;
    indexEstimatedMs: number | null;
    showHamburger: boolean;
    appDragOver: boolean;
}

export const appStore = writable<AppStore>({
    status: "Ready",
    count: 0,
    indexing: false,
    indexDone: 0,
    indexTotal: 0,
    indexEstimatedMs: null,
    showHamburger: false,
    appDragOver: false,
});