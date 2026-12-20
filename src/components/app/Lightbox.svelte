<script lang="ts">
    import {convertFileSrc} from "@tauri-apps/api/core";
    import {IconCheck, IconLibrary, IconPlus, IconZoomReset} from "@tabler/icons-svelte-runes";
    import {onMount} from "svelte";
    import * as api from "$lib/api/index";
    import {collectionStore, loadCollections} from "$lib/stores/collectionStore";
    import Button from "$components/ui/Button.svelte";
    import Close from "$components/ui/Close.svelte";
    import Tooltip from "$components/ui/Tooltip.svelte";

    let {
        imagePath,
        score,
        rawPreview = null,
        onClose,
    }: {
        imagePath: string;
        score: number;
        rawPreview?: Uint8Array | null;
        onClose: () => void;
    } = $props();

    let zoomLevel = $state(1);
    let zoomX = $state(50);
    let zoomY = $state(50);
    let blobUrl: string | null = $state(null);
    let dialog = $state<HTMLDialogElement>();
    let showCollections = $state(false);
    let closing = $state(false);
    let memberIds = $state<Set<number>>(new Set());
    let feedback = $state<string | null>(null);
    let feedbackTimer: ReturnType<typeof setTimeout> | undefined;

    const collections = $derived($collectionStore.collections);

    const fileName = $derived(imagePath.split("\\").pop());
    const displaySrc = $derived(blobUrl ?? convertFileSrc(imagePath));

    $effect(() => {
        if (!rawPreview || rawPreview.length === 0) {
            blobUrl = null;
            return;
        }
        const url = URL.createObjectURL(
            new Blob([new Uint8Array(rawPreview)], {type: "image/jpeg"}),
        );
        blobUrl = url;
        return () => URL.revokeObjectURL(url);
    });

    onMount(() => {
        dialog?.showModal();
        dialog?.focus();
        loadCollections();
        api.getImageCollections(imagePath)
            .then((cols) => {
                memberIds = new Set(cols.map((c) => c.id));
                syncStore();
            })
            .catch((e) => console.error("Failed to load image collections:", e));
    });

    function syncStore() {
        collectionStore.update((st) => ({
            ...st,
            imageCollectionsMap: new Map(st.imageCollectionsMap).set(imagePath, new Set(memberIds)),
        }));
    }

    function requestClose() {
        if (closing) return;
        closing = true;
    }

    function handleAnimationEnd(e: AnimationEvent) {
        if (closing && e.target === dialog) onClose();
    }

    function showFeedback(message: string) {
        feedback = message;
        clearTimeout(feedbackTimer);
        feedbackTimer = setTimeout(() => (feedback = null), 2500);
    }

    async function toggleCollection(collection: { id: number; name: string }) {
        const wasIn = memberIds.has(collection.id);

        const optimistic = new Set(memberIds);
        if (wasIn) optimistic.delete(collection.id);
        else optimistic.add(collection.id);
        memberIds = optimistic;
        showFeedback(wasIn ? `Removed from "${collection.name}"` : `Added to "${collection.name}"`);

        try {
            if (wasIn) await api.removeFromCollection(collection.id, imagePath);
            else await api.addToCollection(collection.id, imagePath);
            syncStore();
        } catch (e) {
            console.error("Failed to update collection:", e);
            const reverted = new Set(memberIds);
            if (wasIn) reverted.add(collection.id);
            else reverted.delete(collection.id);
            memberIds = reverted;
            showFeedback(`Could not update "${collection.name}"`);
        }
    }

    function handleWheel(e: WheelEvent) {
        e.preventDefault();
        const delta = e.deltaY > 0 ? -0.2 : 0.2;
        zoomLevel = Math.max(1, Math.min(5, zoomLevel + delta));
    }

    function handleMouseMove(e: MouseEvent & { currentTarget: HTMLElement }) {
        if (zoomLevel <= 1) return;
        const rect = e.currentTarget.getBoundingClientRect();
        zoomX = ((e.clientX - rect.left) / rect.width) * 100;
        zoomY = ((e.clientY - rect.top) / rect.height) * 100;
    }

    function resetZoom() {
        if (zoomLevel > 1) {
            zoomLevel = 1;
            zoomX = 50;
            zoomY = 50;
        }
    }
</script>

<dialog
        bind:this={dialog}
        class="lightbox"
        class:closing
        tabindex="-1"
        oncancel={(e: Event) => {
            e.preventDefault();
            requestClose();
        }}
        onanimationend={handleAnimationEnd}
>
    <div class="lightbox-inner" role="group" aria-label="Image preview">
        <div
                class="lightbox-img-wrap"
                class:zoomed={zoomLevel > 1}
                role="img"
                aria-label={fileName}
                onwheel={handleWheel}
                onmousemove={handleMouseMove}
        >
            <img
                    src={displaySrc}
                    alt={fileName}
                    style:transform="scale({zoomLevel})"
                    style:transform-origin="{zoomX}% {zoomY}%"
            />
        </div>

        <div class="lightbox-meta">
            <span class="lightbox-name">{fileName}</span>
            <span class="lightbox-path">{imagePath}</span>
            <span class="lightbox-score">Match: {(score * 100).toFixed(1)}%</span>
            <span class="lightbox-zoom">{Math.round(zoomLevel * 100)}%</span>
            <Tooltip text="Reset zoom">
                <Button variant="secondary" iconOnly={true} ariaLabel="Reset zoom" onclick={resetZoom}>
                    <IconZoomReset size={22} />
                </Button>
            </Tooltip>
            <div class="collection-control">
                <Tooltip text="Add or remove this image in collections">
                    <Button variant="secondary" iconOnly={true} ariaLabel="Add to collection" onclick={() => (showCollections = !showCollections)}>
                        <IconLibrary size={22} />
                    </Button>
                </Tooltip>

                {#if showCollections}
                    <div class="collection-menu" role="menu">
                        <span class="collection-title">Collections</span>

                        {#if collections.length === 0}
                            <span class="collection-empty">No collections yet</span>
                        {:else}
                            {#each collections as collection (collection.id)}
                                {@const inCollection = memberIds.has(collection.id)}
                                <Button
                                        variant={inCollection ? "primary" : "secondary"}
                                        fontSize="small"
                                        onclick={() => toggleCollection(collection)}
                                >
                                    {#if inCollection}
                                        <IconCheck size={14} />
                                    {:else}
                                        <IconPlus size={14} />
                                    {/if}
                                    {collection.name}
                                </Button>
                            {/each}
                        {/if}

                        {#if feedback}
                            <span class="collection-feedback" role="status">{feedback}</span>
                        {/if}
                    </div>
                {/if}
            </div>
        </div>

        <div class="lightbox-close">
            <Close onclick={requestClose} tooltipText="Close the lightbox" />
        </div>
    </div>
</dialog>

<style>
    .lightbox {
        width: 100vw;
        height: 100vh;
        max-width: 100vw;
        max-height: 100vh;
        margin: 0;
        padding: 0;
        border: none;
        background: transparent;
        display: grid;
        place-items: center;
    }

    .lightbox::backdrop {
        background: var(--overlay-dim);
        backdrop-filter: blur(6px);
    }

    .lightbox[open] {
        animation: lightbox-in 0.2s ease-out;
    }

    .lightbox[open]::backdrop {
        animation: backdrop-in 0.2s ease-out;
    }

    .lightbox.closing {
        animation: lightbox-out 0.18s ease-in forwards;
    }

    .lightbox.closing::backdrop {
        animation: backdrop-out 0.18s ease-in forwards;
    }

    @keyframes lightbox-in {
        from {
            opacity: 0;
            transform: scale(0.96);
        }
        to {
            opacity: 1;
            transform: scale(1);
        }
    }

    @keyframes lightbox-out {
        to {
            opacity: 0;
            transform: scale(0.96);
        }
    }

    @keyframes backdrop-in {
        from {
            opacity: 0;
        }
        to {
            opacity: 1;
        }
    }

    @keyframes backdrop-out {
        to {
            opacity: 0;
        }
    }

    .lightbox-inner {
        position: relative;
        width: fit-content;
        max-width: 90vw;
        display: flex;
        flex-direction: column;
        gap: 12px;
    }

    .lightbox-img-wrap {
        overflow: hidden;
        border-radius: 8px;
        border: var(--border-medium) solid var(--primary-dark);
        display: flex;
        align-items: center;
        justify-content: center;
        background: var(--header-background);
        padding: 0;
    }

    .lightbox-img-wrap img {
        display: block;
        max-width: 85vw;
        max-height: 75vh;
        width: auto;
        height: auto;
        object-fit: contain;
        transition: transform 0.1s ease;
        pointer-events: none;
        user-select: none;
    }

    .lightbox-meta {
        display: flex;
        gap: 16px;
        align-items: center;
        padding: 0 4px;
        flex-wrap: wrap;
    }

    .lightbox-name {
        font-size: var(--font-small);
        color: var(--primary-very-light);
        font-weight: 500;
    }

    .lightbox-path {
        font-size: var(--font-xsmall);
        color: var(--primary-very-light);
        flex: 1;
        overflow: hidden;
        text-overflow: ellipsis;
        white-space: nowrap;
        min-width: 0;
    }

    .lightbox-score {
        font-family: var(--secondary-font), serif;
        font-size: var(--font-small);
        font-weight: 600;
        color: var(--primary-light);
    }

    .lightbox-zoom {
        font-family: var(--secondary-font), serif;
        font-size: var(--font-small);
        color: var(--primary-light);
        min-width: 44px;
        text-align: right;
    }

    .lightbox-close {
        position: absolute;
        top: -12px;
        right: -12px;
        width: 36px;
        height: 36px;
        display: flex;
        align-items: center;
        justify-content: center;
        background: var(--header-background);
        border: var(--border-medium) solid var(--primary-dark);
        border-radius: 50%;
    }

    .lightbox-close:hover :global(.close-button) {
        border-radius: 50%;
    }

    .lightbox-close :global(.close-button-wrapper) {
        position: static;
    }

    .lightbox-close :global(.close-button) {
        color: var(--primary-light);
    }

    .collection-control {
        position: relative;
    }

    .collection-menu {
        position: absolute;
        bottom: calc(100% + 8px);
        right: 0;
        display: flex;
        flex-direction: column;
        gap: 6px;
        min-width: 220px;
        max-height: 320px;
        overflow-y: auto;
        padding: 12px;
        background: var(--header-background);
        border: var(--border-small) solid var(--primary-dark);
        border-radius: 10px;
        box-shadow: var(--shadow-card);
    }

    .collection-menu :global(.btn) {
        width: 100%;
        justify-content: flex-start;
    }

    .collection-title {
        font-family: var(--secondary-font), serif;
        font-size: var(--font-small);
        font-weight: 600;
        letter-spacing: 1px;
        text-transform: uppercase;
        color: var(--primary-very-light);
        padding: 0 4px 6px;
        border-bottom: var(--border-small) solid var(--primary-dark);
        margin-bottom: 4px;
    }

    .collection-empty {
        padding: 8px 4px;
        font-size: var(--font-small);
        color: var(--primary-very-light);
    }

    .collection-feedback {
        margin-top: 6px;
        padding-top: 8px;
        border-top: var(--border-small) solid var(--primary-dark);
        font-size: var(--font-small);
        color: var(--primary-light);
    }

    .lightbox:focus {
        outline: none;
    }

    @media (max-width: 480px) {
        .lightbox-inner {
            max-width: 95vw;
        }

        .lightbox-path {
            display: none;
        }
    }
</style>