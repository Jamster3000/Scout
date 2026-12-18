import {writable} from 'svelte/store';
import type {Hit} from "$types/search";

export interface SearchState {
    query: string;
    results: Hit[];
    visibleResults: Hit[];
    searching: boolean;
    thumbLoadedCount: number;
    thumbLoading: boolean;
}

export const searchStore = writable<SearchState>({
    query: "",
    results: [],
    visibleResults: [],
    searching: false,
    thumbLoadedCount: 0,
    thumbLoading: false,
});