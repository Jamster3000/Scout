<script lang="ts">
    import Gallery from "#components/app/Gallery.svelte";
    import Tooltip from "#components/ui/Tooltip.svelte";
    import {IconMinus, IconPhoto, IconTrash, IconTrashX} from "@tabler/icons-svelte-runes";

    type CollectionImage = [string, number, number, number[] | null, null];
    type ContextMenuState = { x: number; y: number; path: string };

    let {
        images,
        selectedCount,
        contextMenu,
        onOpen,
        onRemove,
        onDeleteFromDb,
        onDeleteFromSystem,
    }: {
        images: CollectionImage[];
        selectedCount: number;
        contextMenu: ContextMenuState | null;
        onOpen: (path: string) => void;
        onRemove: (path: string) => void;
        onDeleteFromDb: (path: string) => void;
        onDeleteFromSystem: (path: string) => void;
    } = $props();
</script>

<div class="gallery-wrapper">
    {#if images.length > 0}
        <Gallery items={images} subtitle="No images in this collection. Search for some images first." showTotalSearchCount={false} />
    {:else}
        <div class="empty-state">
            <p>No images in this collection</p>
        </div>
    {/if}
</div>

{#if contextMenu}
    {const menu = $derived(contextMenu)}
    <div class="collection-context-menu" style:left="{menu.x}px" style:top="{menu.y}px" role="menu">
        {#if selectedCount > 1}
            <div class="ctx-header">{selectedCount} images selected</div>
        {/if}
        <Tooltip text="View image in lightbox" position="right">
            <button type="button" class="menu-item" onclick={() => onOpen(menu.path)}>
                <IconPhoto size={22} /> Open
            </button>
        </Tooltip>
        <Tooltip text="Remove from this collection (stays in index and on disk)" position="right">
            <button type="button" class="menu-item" onclick={() => onRemove(menu.path)}>
                <IconMinus size={22} /> Remove from collection
            </button>
        </Tooltip>
        <Tooltip text="Remove from Scout's index (file stays on disk)" position="right">
            <button type="button" class="menu-item menu-warn" onclick={() => onDeleteFromDb(menu.path)}>
                <IconTrashX size={22} /> Delete from database
            </button>
        </Tooltip>
        <Tooltip text="Permanently delete this file from storage" position="right">
            <button type="button" class="menu-item menu-danger" onclick={() => onDeleteFromSystem(menu.path)}>
                <IconTrash size={22} /> Delete from system
            </button>
        </Tooltip>
    </div>
{/if}

<style>
    .gallery-wrapper {
        flex: 1;
        display: flex;
        flex-direction: column;
        overflow: hidden;
        min-height: 0;
        padding-top: 15px;
    }

    .empty-state {
        flex: 1;
        display: flex;
        align-items: center;
        justify-content: center;
        color: var(--primary-very-light);
        font-size: var(--font-small);
    }

    .collection-context-menu {
        position: fixed;
        background: var(--background);
        border: var(--border-small) solid var(--primary-dark);
        border-radius: 8px;
        padding: 6px;
        min-width: 200px;
        box-shadow: var(--shadow-modal);
        z-index: 100;
        display: flex;
        flex-direction: column;
        gap: 1px;
    }

    .ctx-header {
        padding: 6px 10px 8px;
        font-size: var(--font-xsmall);
        color: var(--primary-very-light);
        text-transform: uppercase;
        letter-spacing: 1px;
        border-bottom: var(--border-small) solid var(--primary-dark);
        margin-bottom: 4px;
    }

    .menu-item {
        display: flex;
        align-items: center;
        gap: 8px;
        padding: 8px 10px;
        border-radius: 4px;
        background: transparent;
        border: none;
        color: var(--primary-very-light);
        font-family: inherit;
        font-size: var(--font-xsmall);
        cursor: pointer;
        text-align: left;
        transition: all 0.15s;
    }

    .menu-item:hover {
        background: var(--primary-tint-soft);
        color: var(--text-color);
    }

    .menu-warn {
        color: var(--primary-warn);
    }

    .menu-warn:hover {
        background: var(--warn-tint);
    }

    .menu-danger {
        color: var(--primary-danger);
    }

    .menu-danger:hover {
        background: var(--primary-danger-tint);
    }
</style>
