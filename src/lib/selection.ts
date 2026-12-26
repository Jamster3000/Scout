import {get} from "svelte/store";
import {selectionStore} from "#lib/stores/selectionStore.ts";
import {searchStore} from "#lib/stores/searchStore.ts";
import {collectionStore} from "#lib/stores/collectionStore.ts";
import {modals} from "#lib/stores/modalStore.ts";
import * as api from "#lib/api/index.ts";
import {appStore} from "#lib/stores/appStore.ts";

export function handleWindowClick(e: MouseEvent) {
    selectionStore.update(s => ({ ...s, contextMenu: null }));
    appStore.update(s => ({ ...s, showHamburger: false }));

    if (!(e.target as Element).closest(".card")) {
        clearSelection();
    }
}

export function handleKeydown(e: KeyboardEvent) {
    const inTextField =
        e.target instanceof HTMLInputElement ||
        e.target instanceof HTMLTextAreaElement;

    if ((e.ctrlKey || e.metaKey) && e.key === "a" && !inTextField) {
        e.preventDefault();
        const searchState = get(searchStore);
        const allPaths = new Set(searchState.visibleResults.map(([p]) => p));
        selectionStore.update(s => ({ ...s, selectedPaths: allPaths }));
        return;
    }

    if (e.key !== "Escape") return;

    selectionStore.update(s => ({
        ...s,
        selectedImage: null,
        contextMenu: null
    }));
}

export function targetPaths(): string[] {
    const state = get(selectionStore);
    if (state.selectedPaths.size > 0) return [...state.selectedPaths];
    return state.contextMenu ? [state.contextMenu.path] : [];
}

export function clearSelection() {
    selectionStore.update(s => ({
        ...s,
        selectedPaths: new Set(),
        lastClickedIndex: null
    }));
}

export function closeContextMenu() {
    selectionStore.update(s => ({ ...s, contextMenu: null }));
}

export function handleCardClick(e: MouseEvent, path: string, index: number) {
    const state = get(selectionStore);
    const searchState = get(searchStore);

    if (e.ctrlKey || e.metaKey) {
        const next = new Set(state.selectedPaths);
        if (next.has(path)) next.delete(path);
        else next.add(path);
        selectionStore.update(s => ({
            ...s,
            selectedPaths: next,
            lastClickedIndex: index
        }));
    } else if (e.shiftKey && state.lastClickedIndex !== null) {
        selectRange(state.lastClickedIndex, index);
    } else {
        const hit = searchState.visibleResults[index];
        const score = hit?.[1] ?? 0;
        const rawPreview = hit?.[4] ?? null;
        selectionStore.update(s => ({
            ...s,
            selectedPaths: new Set([path]),
            lastClickedIndex: index,
            selectedImage: { path, score, rawPreview }
        }));
    }
}

function selectRange(from: number, to: number) {
    const searchState = get(searchStore);
    const start = Math.min(from, to);
    const end = Math.max(from, to);
    const next = new Set(get(selectionStore).selectedPaths);

    for (let i = start; i <= end; i++) {
        const hit = searchState.visibleResults[i];
        if (hit) next.add(hit[0]);
    }
    selectionStore.update(s => ({ ...s, selectedPaths: next }));
}

export function openCardMenu(e: MouseEvent, path: string, index: number) {
    e.preventDefault();
    e.stopPropagation();
    const state = get(selectionStore);
    if (!state.selectedPaths.has(path)) {
        selectionStore.update(s => ({
            ...s,
            selectedPaths: new Set([path]),
            lastClickedIndex: index
        }));
    }
    const menuW = 210;
    const menuH = state.selectedPaths.size > 1 ? 180 : 320;
    selectionStore.update(s => ({
        ...s,
        contextMenu: {
            x: e.clientX + menuW > window.innerWidth ? e.clientX - menuW : e.clientX,
            y: e.clientY + menuH > window.innerHeight ? e.clientY - menuH : e.clientY,
            path,
        }
    }));
}

export async function openImage(path: string) {
    closeContextMenu();
    try {
        await api.openPath(path);
    } catch (e) {
        console.error(e);
    }
}

export async function showInFolder(path: string) {
    closeContextMenu();
    try {
        await api.showInFolder(path);
    } catch (e) {
        console.error(e);
    }
}

export async function copyPath(path: string) {
    closeContextMenu();
    await navigator.clipboard.writeText(path);
}

export async function markFeedback(signal: 1 | -1) {
    const paths = targetPaths();
    const query = get(searchStore).query.trim();
    closeContextMenu();

    if (paths.length === 0) return;
    if (!query) {
        console.warn("Feedback needs an active search query");
        return;
    }

    try {
        for (const path of paths) {
            await api.markFeedback(path, signal, query);

            const nextFlash = new Map(get(selectionStore).feedbackFlash)
                .set(path, signal === 1 ? "correct" : "incorrect");
            selectionStore.update(s => ({ ...s, feedbackFlash: nextFlash }));

            setTimeout(() => {
                selectionStore.update(curr => {
                    const next = new Map(curr.feedbackFlash);
                    next.delete(path);
                    return { ...curr, feedbackFlash: next };
                });
            }, 1500);
        }

        if (signal === -1) {
            selectionStore.update(s => ({ ...s, deletingPaths: new Set(paths) }));
            await new Promise(r => setTimeout(r, 500));
            removeResults(paths);
            clearSelection();
            selectionStore.update(s => ({ ...s, deletingPaths: new Set() }));
        }
    } catch (e) {
        console.error(e);
    }
}

export function deleteSelected(type: "db" | "system") {
    const paths = targetPaths();
    closeContextMenu();
    if (paths.length === 0) return;
    modals.open("confirmation", { type, paths });
}

export function removeResults(paths: string[]) {
    const removed = new Set(paths);

    searchStore.update(s => {
        const filtered = s.results.filter(([p]) => !removed.has(p));
        const loadedBefore = s.results.slice(0, s.thumbLoadedCount);
        const removedLoaded = loadedBefore.filter(([p]) =>removed.has(p)).length;
        const thumbLoadedCount = s.thumbLoadedCount - removedLoaded;
        return {
            ...s,
            results: filtered,
            thumbLoadedCount,
            visibleResults: filtered.slice(0, thumbLoadedCount),
        };
    });
}

export async function removePaths(type: "db" | "system", paths: string[]) {
    selectionStore.update(s => ({ ...s, deletingPaths: new Set(paths) }));
    await new Promise(r => setTimeout(r, 500));
    try {
        for (const path of paths) {
            if (type === "db") await api.deleteFromDb(path);
            else await api.deleteFromSystem(path);
        }
        removeResults(paths);
        clearSelection();
    } catch (e) {
        console.error(e);
    }
    selectionStore.update(s => ({ ...s, deletingPaths: new Set() }));
}

export async function addToCollection(collectionId: number) {
    const paths = targetPaths();
    closeContextMenu();
    if (paths.length === 0) return;

    try {
        const colState = get(collectionStore);
        const nextMap = new Map(colState.imageCollectionsMap);

        for (const path of paths) {
            await api.addToCollection(collectionId, path);
            const set = new Set(nextMap.get(path) || []);
            set.add(collectionId);
            nextMap.set(path, set);
        }
        collectionStore.update(s => ({ ...s, imageCollectionsMap: nextMap }));
    } catch (e) {
        console.error("Failed to add to collection:", e);
    }
}

export async function removeFromCollection(collectionId: number) {
    const state = get(selectionStore);
    const path = state.contextMenu?.path;
    closeContextMenu();
    if (!path) return;

    try {
        await api.removeFromCollection(collectionId, path);
        collectionStore.update(s => {
            const nextMap = new Map(s.imageCollectionsMap);
            const set = nextMap.get(path);
            if (set) {
                set.delete(collectionId);
                nextMap.set(path, set);
            }
            return { ...s, imageCollectionsMap: nextMap };
        });
    } catch (e) {
        console.error("Failed to remove from collection:", e);
    }
}