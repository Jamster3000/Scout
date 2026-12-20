<script lang="ts">
    import '../app.css';
    import {onMount} from "svelte";
    import {listen, type UnlistenFn} from "@tauri-apps/api/event";
    import {initApp, refreshIndexedCount} from "$lib/appService";
    import {appStore} from "$lib/stores/appStore";

    let {children} = $props();

    let reindexing = false;
    let settleTimer: ReturnType<typeof setTimeout> | undefined;

    function finishIndexing() {
        clearTimeout(settleTimer);
        reindexing = false;
        appStore.update((s) => ({
            ...s,
            indexing: false,
            indexDone: 0,
            indexTotal: 0,
            indexEstimatedMs: null,
            status: "Ready",
        }));
        refreshIndexedCount();
    }

    onMount(() => {
        const unlisteners: Promise<UnlistenFn>[] = [
            listen<{ done: number; total: number; estimated_remaining_ms: number | null }>("index-progress", (event) => {
                const {done, total, estimated_remaining_ms} = event.payload;
                clearTimeout(settleTimer);
                if (total > 0 && done >= total) {
                    settleTimer = setTimeout(finishIndexing, 1500);
                }
                appStore.update((s) => ({
                    ...s,
                    indexing: true,
                    indexDone: done,
                    indexTotal: total,
                    indexEstimatedMs: estimated_remaining_ms,
                    status: `${reindexing ? "Re-indexing" : "Indexing"} ${done} / ${total}`,
                }));
            }),

            listen<number>("reindex-started", (event) => {
                reindexing = true;
                appStore.update((s) => ({
                    ...s,
                    indexing: true,
                    indexDone: 0,
                    indexTotal: event.payload,
                    indexEstimatedMs: null,
                    status: `Re-indexing 0 / ${event.payload}`,
                }));
            }),

            listen("index-complete", () => {
                finishIndexing();
            }),
        ];

        initApp();

        return () => {
            clearTimeout(settleTimer);
            for (const unlisten of unlisteners) unlisten.then((fn) => fn());
        };
    });
</script>

{@render children()}