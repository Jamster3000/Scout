<script lang="ts">
    import '../app.css';
    import {onDestroy, onMount} from "svelte";
    import {listen, type UnlistenFn} from "@tauri-apps/api/event";
    import {initApp, refreshIndexedCount} from "#lib/appService.ts";
    import {appStore} from "#lib/stores/appStore.ts";
    import {modals} from "#lib/stores/modalStore.ts";
    import {findUpdate} from "#lib/updater.ts";
    import {flashActivity} from "#lib/status.ts";

    let {children} = $props();

    const ETA_TIME_CONSTANT_MS = 3000;

    let settleTimer: ReturnType<typeof setTimeout> | undefined;
    let smoothedEtaMs: number | null = null;
    let lastEtaAt = 0;

    function roundEta(ms: number): number {
        const step = ms >= 600_000 ? 10_000 : ms >= 60_000 ? 5_000 : 1_000;
        return Math.round(ms / step) * step;
    }

    function smoothEta(rawMs: number | null): number | null {
        if (rawMs === null) {
            smoothedEtaMs = null;
            return null;
        }

        const now = performance.now();
        if (smoothedEtaMs === null) {
            smoothedEtaMs = rawMs;
        } else {
            const elapsed = now - lastEtaAt;
            const expected = Math.max(0, smoothedEtaMs - elapsed);
            const weight = 1 - Math.exp(-elapsed / ETA_TIME_CONSTANT_MS);
            smoothedEtaMs = expected + weight * (rawMs - expected);
        }
        lastEtaAt = now;

        return roundEta(smoothedEtaMs);
    }

    function finishIndexing() {
        clearTimeout(settleTimer);
        smoothedEtaMs = null;
        appStore.update((s) => ({
            ...s,
            indexing: false,
            reindexing: false,
            indexDone: 0,
            indexTotal: 0,
            indexEstimatedMs: null,
            activity: null,
        }));
        refreshIndexedCount();
    }

    async function checkForUpdate(): Promise<void> {
        const update = await findUpdate();
        if (update) modals.open("update", {update});
    }

    onMount(() => {
        const unlisteners: Promise<UnlistenFn>[] = [
            listen<{ done: number; total: number; estimated_remaining_ms: number | null }>("index-progress", (event) => {
                const {done, total, estimated_remaining_ms} = event.payload;
                clearTimeout(settleTimer);

                // On the final update the exact value is used, so it reads 0 instead of a smoothed number.
                const complete = total > 0 && done >= total;
                if (complete) {
                    settleTimer = setTimeout(finishIndexing, 1500);
                }

                appStore.update((s) => ({
                    ...s,
                    indexing: true,
                    indexDone: done,
                    indexTotal: total,
                    indexEstimatedMs: complete ? estimated_remaining_ms : smoothEta(estimated_remaining_ms),
                }));
            }),

            listen<number>("reindex-started", (event) => {
                smoothedEtaMs = null;
                appStore.update((s) => ({
                    ...s,
                    indexing: true,
                    reindexing: true,
                    indexDone: 0,
                    indexTotal: event.payload,
                    indexEstimatedMs: null,
                }));
            }),

            listen<string>("header-status-set", (event) => {
                console.log(event.payload);
                flashActivity(event.payload, 0);
            }),

            listen("index-complete", () => {
                finishIndexing();
            }),

            listen<{ file_index: number, file_count: number; percent: number }>("model-download-progress", (event) => {
                const {file_index, file_count, percent} = event.payload;
                flashActivity(`Downloading model: file ${file_index + 1} of ${file_count}, ${percent}%`, 0);
            }),

            listen<string>("model-download-complete", () => {
                flashActivity("Model downloaded.", 0);
            }),

            listen<{ model_id: string; message: string }>("model-download-failed", (event) => {
                flashActivity(`Model download failed: ${event.payload.message}`, 0);
            }),
        ];

        initApp();

        return () => {
            clearTimeout(settleTimer);
            for (const unlisten of unlisteners) unlisten.then((fn) => fn());
        };
    });

    checkForUpdate();
    const updateTimer = setInterval(checkForUpdate, 60 * 60 * 1000);

    onDestroy(() => clearInterval(updateTimer));
</script>

{@render children()}