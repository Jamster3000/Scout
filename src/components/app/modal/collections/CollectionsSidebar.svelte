<script lang="ts">
    import Button from "#components/ui/Button.svelte";
    import Tooltip from "#components/ui/Tooltip.svelte";
    import {IconPlus} from "@tabler/icons-svelte-runes";
    import type {Collection} from "#lib/types/collection.ts";

    let {collections, selectedId, onSelect, onCreate}: {
        collections: Collection[];
        selectedId: number | null;
        onSelect: (id: number) => void;
        onCreate: () => void;
    } = $props();
</script>

<aside class="collections-sidebar">
    <div class="sidebar-header">
        <h3>Collections</h3>
        <Tooltip text="Create a new collection" position="left">
            <Button variant="transparent" iconOnly onclick={onCreate} ariaLabel="New collection">
                <IconPlus size={18} />
            </Button>
        </Tooltip>
    </div>

    <div class="collections-list">
        {#each collections as collection (collection.id)}
            <div class={['collection-item-wrapper', { active: selectedId === collection.id }]}>
                <Tooltip text={collection.description || `Open "${collection.name}"`} position="right">
                    <Button variant="transparent" type="button" onclick={() => onSelect(collection.id)}>
                        {collection.name}
                    </Button>
                </Tooltip>
            </div>
        {/each}
    </div>
</aside>

<style>
    .collections-sidebar {
        width: 280px;
        border-right: var(--border-small) solid var(--primary-dark);
        display: flex;
        flex-direction: column;
        background: var(--background);
        flex-shrink: 0;
        overflow: hidden;
    }

    .sidebar-header {
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding: 16px 20px;
        border-bottom: var(--border-small) solid var(--primary-dark);
        height: 75px;
    }

    .sidebar-header h3 {
        color: var(--primary-very-light);
        font-size: var(--font-xsmall);
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 1px;
    }

    .collections-list {
        flex: 1;
        overflow-y: auto;
        display: flex;
        flex-direction: column;
        gap: 6px;
        padding: 12px 8px;
    }

    .collections-list::-webkit-scrollbar {
        width: 6px;
    }

    .collections-list::-webkit-scrollbar-track {
        background: transparent;
    }

    .collections-list::-webkit-scrollbar-thumb {
        background: var(--primary-tint-strong);
        border-radius: 3px;
    }

    .collections-list::-webkit-scrollbar-thumb:hover {
        background: var(--primary-tint-half);
    }

    .collection-item-wrapper {
        width: 100%;
        display: flex;
        justify-content: center;
    }

    .collection-item-wrapper :global(.btn) {
        width: 92%;
        justify-content: flex-start;
    }

    .collection-item-wrapper.active :global(.btn) {
        border-color: var(--primary);
        background: var(--primary-tint-medium);
    }
</style>
