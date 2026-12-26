import type {Flash} from "#lib/types/feedback.ts";
import {writable} from "svelte/store";

export type SelectedImage = {
    path: string;
    score: number;
    rawPreview: Uint8Array | null;
};

export type MenuState = {
    x: number;
    y: number;
    path: string;
};

export interface SelectionStore {
    selectedPaths: Set<string>;
    deletingPaths: Set<string>;
    feedbackFlash: Map<string, Flash>;
    contextMenu: MenuState | null;
    selectedImage: SelectedImage | null;
    lastClickedIndex: number | null;
}

export const selectionStore = writable<SelectionStore>({
    selectedPaths: new Set(),
    deletingPaths: new Set(),
    feedbackFlash: new Map(),
    contextMenu: null,
    selectedImage: null,
    lastClickedIndex: null,
});