import {writable} from 'svelte/store';

export interface AppStore {
    status: string;
    activity: string | null;
    count: number;
    indexing: boolean;
    reindexing: boolean;
    indexDone: number;
    indexTotal: number;
    indexEstimatedMs: number | null;
    showHamburger: boolean;
    appDragOver: boolean;
}

export const appStore = writable<AppStore>({
    status: "Ready",
    activity: null,
    count: 0,
    indexing: false,
    reindexing: false,
    indexDone: 0,
    indexTotal: 0,
    indexEstimatedMs: null,
    showHamburger: false,
    appDragOver: false,
});