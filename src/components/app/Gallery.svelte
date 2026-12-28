<script lang="ts">
    import {searchStore} from "#lib/stores/searchStore.ts";
    import {appSettings} from "#lib/stores/settingsStore.ts";
    import {appStore} from "#lib/stores/appStore.ts";
    import {selectionStore} from "#lib/stores/selectionStore.ts";
    import {clearSelection} from "#lib/selection.ts";
    import {handleGalleryScroll} from "#lib/search.ts";
    import type {LayoutMode} from "#lib/galleryLayout.ts";
    import type {Hit} from "#lib/types/search.ts";
    import Spinner from "#components/ui/Spinner.svelte";
    import Lightbox from "#components/app/Lightbox.svelte";
    import ContextMenu from "#components/app/ContextMenu.svelte";
    import VirtualGrid from "#components/app/gallery/VirtualGrid.svelte";
    import GalleryCard from "#components/app/gallery/GalleryCard.svelte";

    let {
        items = null,
        subtitle = null,
        showTotalSearchCount = true,
    }: {
        items?: Hit[] | null;
        subtitle?: string | null;
        showTotalSearchCount?: boolean;
    } = $props();

    let displayResults = $derived<Hit[]>(items ?? $searchStore.visibleResults);

    let mode = $derived<LayoutMode>(
        $appSettings.image_layout === "masonry" ? "masonry"
            : $appSettings.image_layout === "single" ? "single"
                : "grid",
    );

    let mainEl = $state<HTMLElement>();
</script>

<main bind:this={mainEl} onscroll={handleGalleryScroll}>
    {#if showTotalSearchCount}
        <div class="count-bar">
            <span>{$appStore.count} images indexed</span>
            {#if displayResults.length > 0}
                <span class="result-count">{displayResults.length} results</span>
            {/if}
        </div>
    {/if}

    {#if displayResults.length === 0}
        <div class="empty">
            <div class="empty-radar">
                <Spinner large={true}/>
            </div>
            <p class="empty-text">
                {subtitle}
            </p>
        </div>
    {:else}
        <VirtualGrid
                items={displayResults}
                {mode}
                scroller={mainEl}
                onBackgroundClick={clearSelection}
                card={card}
        />
    {/if}
</main>

{#snippet card(index: number, x: number, y: number, w: number, h: number)}
    {const hit = $derived(displayResults[index])}
    <GalleryCard path={hit[0]} score={hit[1]} thumb={hit[3]} {index} {x} {y} {w} {h} />
{/snippet}

{#if $selectionStore.selectedImage}
    <Lightbox
            imagePath={$selectionStore.selectedImage.path}
            score={$selectionStore.selectedImage.score}
            rawPreview={$selectionStore.selectedImage.rawPreview}
            onClose={() => selectionStore.update((s: any) => ({ ...s, selectedImage: null }))}
    />
{/if}

<ContextMenu />

<style>
    main {
        flex: 1;
        position: relative;
        overflow-y: auto;
        padding: 0 24px 24px;
        display: flex;
        flex-direction: column;
    }

    main::-webkit-scrollbar {
        width: 5px;
    }

    main::-webkit-scrollbar-track {
        background: transparent;
    }

    main::-webkit-scrollbar-thumb {
        background: var(--primary-dark);
        border-radius: 3px;
    }

    .count-bar {
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding: 9px 0;
        font-size: var(--font-small);
        color: var(--primary-light);
        letter-spacing: 1px;
        border-bottom: var(--border-small) solid var(--primary-dark);
        margin-bottom: 16px;
        flex-shrink: 0;
    }

    .result-count {
        color: var(--primary);
    }

    .empty {
        display: flex;
        flex-direction: column;
        align-items: center;
        justify-content: center;
        flex: 1;
        gap: 28px;
    }

    .empty-radar {
        position: relative;
        width: 140px;
        height: 140px;
        display: flex;
        align-items: center;
        justify-content: center;
    }

    .empty-text {
        color: var(--primary-very-light);
        font-size: 13px;
        letter-spacing: 1px;
    }

    @media (max-width: 680px) {
        main {
            padding: 0 12px 12px;
        }
    }
</style>
