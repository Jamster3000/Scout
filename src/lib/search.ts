import {get} from 'svelte/store';
import * as api from "#lib/api/index.ts";
import {searchStore} from "#lib/stores/searchStore.ts";
import {appStore} from "#lib/stores/appStore.ts";
import type {Hit, ScoredHit} from "#lib/types/search.ts";
import {clearThumbUrls} from "#lib/thumbs.ts";

const THUMB_PAGE_SIZE = 40;
let debounceTimer: ReturnType<typeof setTimeout> | undefined;

export function scheduleSearch() {
    clearTimeout(debounceTimer);
    debounceTimer = setTimeout(search, 400);
}

export async function search() {
    const { query } = get(searchStore);

    if (!query.trim()) {
        searchStore.update(s => ({
            ...s,
            results: [],
            visibleResults: [],
            thumbLoadedCount: 0
        }));

        appStore.update(s => ({ ...s, status: "Ready" }));
        return;
    }

    searchStore.update(s => ({ ...s, searching: true }));
    appStore.update(s => ({ ...s, status: "Searching..." }));

    try {
        const ranked = await api.search(query);
        await showResults(ranked, `${ranked.length} results`);
    } catch (e) {
        appStore.update(s => ({ ...s, status: "Search failed" }));
        console.error(e);
    } finally {
        searchStore.update(s => ({ ...s, searching: false }));
    }
}

export async function findSimilar(path: string) {
    searchStore.update(s => ({ ...s, searching: true }));
    appStore.update(s => ({ ...s, status: "Finding similar..." }));
    try {
        const ranked = await api.findSimilar(path);
        await showResults(ranked, `${ranked.length} similar images`);
        searchStore.update(s => ({ ...s, query: "" }));
    } catch (e) {
        appStore.update(s => ({ ...s, status: "Failed" }));
        console.error(e);
    } finally {
        searchStore.update(s => ({ ...s, searching: false }));
    }
}

export async function refreshResults() {
    const { query } = get(searchStore);
    if (query.trim()) {
        await search();
    } else {
        searchStore.update(s => ({
            ...s,
            results: [],
            visibleResults: [],
            thumbLoadedCount: 0
        }));
    }
}

async function showResults(ranked: ScoredHit[], message: string) {
    clearThumbUrls();
    const results: Hit[] = ranked.map(
        ([path, score, ratio]) => [path, score, ratio, null, null]
    );
    searchStore.update(s => ({
        ...s,
        results,
        thumbLoadedCount: 0,
        visibleResults: results.slice(0, THUMB_PAGE_SIZE)
    }));
    appStore.update(s => ({ ...s, status: message }));
    await loadNextThumbnailPage();
}

export async function loadNextThumbnailPage() {
    const state = get(searchStore);
    if (state.thumbLoading || state.thumbLoadedCount >= state.results.length) return;

    searchStore.update(s => ({ ...s, thumbLoading: true }));

    const paths = state.results
        .slice(state.thumbLoadedCount, state.thumbLoadedCount + THUMB_PAGE_SIZE)
        .map(([p]) => p);

    try {
        const fetched = await api.getThumbnails(paths);
        const byPath = new Map<string, { thumb: Uint8Array | null; raw: Uint8Array | null }>();
        for (const [p, thumb, raw] of fetched) {
            byPath.set(p, { thumb, raw });
        }

        const updatedResults = state.results.map((hit): Hit => {
            const got = byPath.get(hit[0]);
            return got ? [hit[0], hit[1], hit[2], got.thumb, got.raw] : hit;
        });

        const newLoadedCount = state.thumbLoadedCount + paths.length;
        searchStore.update(s => ({
            ...s,
            results: updatedResults,
            thumbLoadedCount: newLoadedCount,
            visibleResults: updatedResults.slice(0, newLoadedCount),
            thumbLoading: false
        }));
    } catch (e) {
        console.error("Failed to load thumbnails:", e);
        searchStore.update(s => ({ ...s, thumbLoading: false }));
    }
}

export function handleGalleryScroll(e: Event) {
    const el = e.currentTarget as HTMLElement;
    const nearBottom = el.scrollHeight - el.scrollTop - el.clientHeight < 400;
    if (nearBottom) loadNextThumbnailPage().then();
}