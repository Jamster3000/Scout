import {writable} from 'svelte/store';
import type {Collection} from "#lib/types/collection.ts";
import * as api from "#lib/api/index.ts";

export interface CollectionState {
    collections: Collection[];
    imageCollectionsMap: Map<string, Set<number>>;
}

export const collectionStore = writable<CollectionState>({
    collections: [],
    imageCollectionsMap: new Map(),
});

export async function loadCollections() {
    try {
        const collections = await api.getCollections();
        collectionStore.update(s => ({ ...s, collections }));
    } catch (e) {
        console.error("Failed to load collections:", e);
    }
}

export async function loadImageCollections(paths: string[]) {
    collectionStore.update(s => {
        const next = new Map(s.imageCollectionsMap);
        // Async fetch for paths not yet cached
        (async () => {
            for (const path of paths) {
                if (!next.has(path)) {
                    try {
                        const cols = await api.getImageCollections(path);
                        next.set(path, new Set(cols.map(c => c.id)));
                    } catch (e) {
                        console.error(`Failed to load collections for ${path}:`, e);
                    }
                }
            }
            collectionStore.update(curr => ({ ...curr, imageCollectionsMap: new Map(next) }));
        })();
        return s;
    });
}