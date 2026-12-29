<script lang="ts">
    import {onMount} from "svelte";
    import {listen, type UnlistenFn} from "@tauri-apps/api/event";
    import * as api from "#lib/api/index.ts";
    import {modals} from "#lib/stores/modalStore.ts";
    import {appSettings} from "#lib/stores/settingsStore.ts";
    import Modal from "#components/ui/Modal.svelte";
    import Button from "#components/ui/Button.svelte";

    type ModelStatus = {
        id: string;
        name: string;
        description: string;
        trade_offs: string;
        installed: boolean;
        active: boolean;
        size_bytes: number;
    };

    type Progress = {
        fileIndex: number;
        fileCount: number;
        percent: number;
    };

    let models: ModelStatus[] = $state([]);
    let loading = $state(false);
    let error = $state<string | null>(null);
    let busyId = $state<string | null>(null);
    let downloadingId = $state<string | null>(null);
    let progress = $state<Record<string, Progress>>({});

    let isOpen = $derived($modals.modelManager);

    $effect(() => {
        if (isOpen) refresh();
    });

    onMount(() => {
        const unlisteners: Promise<UnlistenFn>[] = [
            listen<{model_id: string; file_index: number; file_count: number; percent: number}>(
                "model-download-progress",
                (event) => {
                    const p = event.payload;
                    downloadingId = p.model_id;
                    progress = {
                        ...progress,
                        [p.model_id]: {fileIndex: p.file_index, fileCount: p.file_count, percent: p.percent},
                    };
                },
            ),
            listen<{model_id: string}>("model-download-complete", (event) => {
                finishDownload(event.payload.model_id);
                refresh();
            }),
            listen<{model_id: string; message: string}>("model-download-failed", (event) => {
                finishDownload(event.payload.model_id);
                error = event.payload.message;
            }),
        ];

        return () => {
            for (const unlisten of unlisteners) unlisten.then((fn) => fn());
        };
    });

    async function refresh() {
        loading = true;
        error = null;
        try {
            models = await api.getModelStatus();
        } catch (e) {
            error = String(e);
        } finally {
            loading = false;
        }
    }

    function finishDownload(modelId: string) {
        downloadingId = null;
        const {[modelId]: _done, ...rest} = progress;
        progress = rest;
    }

    function progressText(modelId: string): string {
        const p = progress[modelId];
        if (!p) return "Starting…";
        return `File ${p.fileIndex + 1} of ${p.fileCount}, ${p.percent}%`;
    }

    async function startDownload(model: ModelStatus) {
        error = null;
        downloadingId = model.id;
        try {
            await api.startModelDownload(model.id);
        } catch (e) {
            downloadingId = null;
            error = String(e);
        }
    }

    function formatSize(bytes: number): string {
        if (bytes >= 1_000_000_000) return `${(bytes / 1_000_000_000).toFixed(1)} GB`;
        return `${(bytes / 1_000_000).toFixed(1)} MB`;
    }

    function badge(model: ModelStatus): string {
        if (model.active) return "In use";
        if (model.installed) return "Downloaded";
        return "Not downloaded";
    }

    function confirmUse(model: ModelStatus) {
        modals.open("confirmation", {
            title: "Switch Model",
            message:
                "Switching models may require Scout to re-analyse your images, but if you've used this model before it'll switch much quicker. Your folders and collections won't be affected.",
            confirmText: "Switch Model",
            confirmVariant: "danger",
            onConfirm: () => useModel(model),
        });
    }

    async function useModel(model: ModelStatus) {
        busyId = model.id;
        error = null;
        try {
            const catalogue = await api.getAvailableModels();
            const full = catalogue.find((m) => m.id === model.id);
            if (!full) throw new Error(`Unknown model: ${model.id}`);

            await api.setSettings("model_family", full.id);
            await api.setSettings("image_model", full.image_model);
            await api.setSettings("text_model", full.text_model);
            await api.reloadModels();

            appSettings.update((s) => ({
                ...s,
                model_family: full.id,
                image_model: full.image_model,
                text_model: full.text_model,
            }));
            await refresh();
        } catch (e) {
            error = String(e);
        } finally {
            busyId = null;
        }
    }

    function confirmDelete(model: ModelStatus) {
        modals.open("confirmation", {
            title: "Delete Model",
            message: `Delete the files for ${model.name}? You can download it again later. Your indexed images are kept.`,
            confirmText: "Delete",
            confirmVariant: "danger",
            onConfirm: () => deleteModel(model),
        });
    }

    async function deleteModel(model: ModelStatus) {
        busyId = model.id;
        error = null;
        try {
            await api.deleteModel(model.id);
            await refresh();
        } catch (e) {
            error = String(e);
        } finally {
            busyId = null;
        }
    }
</script>

<Modal isOpen={isOpen} title="Manage models" width="min(640px, 94vw)" onClose={() => modals.close("modelManager")}>
    <div class="list">
        {#if loading && models.length === 0}
            <p class="status">Loading models…</p>
        {/if}

        {#each models as model (model.id)}
            <div class={['card', { active: model.active }]}>
                <div class="head">
                    <span class="name">{model.name}</span>
                    <span class={['badge', { 'in-use': model.active }]}>{badge(model)}</span>
                </div>

                <p class="description">{model.description}</p>
                <p class="trade-offs">{model.trade_offs}</p>

                <div class="footer">
                    <span class="size">{formatSize(model.size_bytes)}</span>

                    <div class="actions">
                        {#if model.installed && !model.active}
                            <Button variant="secondary" fontSize="small" disabled={busyId !== null || downloadingId !== null} onclick={() => confirmUse(model)}>
                                Use this model
                            </Button>
                            <Button variant="danger" fontSize="small" disabled={busyId !== null || downloadingId !== null} onclick={() => confirmDelete(model)}>
                                Delete
                            </Button>
                        {:else if !model.installed}
                            {#if downloadingId === model.id}
                                <div class="download">
                                    <div class="progress">
                                        <div class="bar" style="width: {progress[model.id]?.percent ?? 0}%"></div>
                                    </div>
                                    <span class="status">{progressText(model.id)}</span>
                                </div>
                            {:else}
                                <Button variant="primary" fontSize="small" disabled={busyId !== null || downloadingId !== null} onclick={() => startDownload(model)}>
                                    Download
                                </Button>
                            {/if}
                        {/if}
                    </div>
                </div>
            </div>
        {/each}
    </div>

    {#if error}
        <p class="error" role="alert">{error}</p>
    {/if}
</Modal>

<style>
    .list {
        display: flex;
        flex-direction: column;
        gap: 12px;
    }

    .card {
        display: flex;
        flex-direction: column;
        gap: 8px;
        padding: 16px 18px;
        border: var(--border-small) solid var(--primary-dark);
        border-radius: 10px;
        background: var(--scrim-faint);
    }

    .card.active {
        border-color: var(--primary);
    }

    .head {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 12px;
    }

    .name {
        font-size: var(--font-medium);
        font-weight: 600;
        color: var(--text-color);
    }

    .badge {
        font-size: var(--font-small);
        color: var(--primary-very-light);
    }

    .badge.in-use {
        color: var(--primary-light);
    }

    .description,
    .trade-offs {
        margin: 0;
        font-size: var(--font-small);
        line-height: 1.4;
        color: var(--text-color);
    }

    .trade-offs {
        color: var(--primary-very-light);
    }

    .footer {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 12px;
        margin-top: 4px;
    }

    .size {
        font-size: var(--font-medium);
        font-family: var(--secondary-font);
        color: var(--primary-light);
    }

    .actions {
        display: flex;
        gap: 8px;
    }

    .download {
        display: flex;
        flex-direction: column;
        gap: 6px;
        width: 220px;
    }

    .progress {
        height: 6px;
        border-radius: 3px;
        background: var(--primary-dark);
        overflow: hidden;
    }

    .bar {
        height: 100%;
        background: var(--primary);
        transition: width 0.2s ease;
    }

    .status {
        margin: 0;
        font-size: var(--font-small);
        color: var(--primary-very-light);
    }

    .error {
        margin: 12px 0 0;
        font-size: var(--font-small);
        color: var(--primary-danger);
    }
</style>