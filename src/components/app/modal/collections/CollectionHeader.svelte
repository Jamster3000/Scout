<script lang="ts">
    import Button from "#components/ui/Button.svelte";
    import Tooltip from "#components/ui/Tooltip.svelte";
    import {IconEdit, IconPhotoX, IconTrash} from "@tabler/icons-svelte-runes";
    import type {Collection} from "#lib/types/collection.ts";

    let {collection, onEdit, onClear, onDelete}: {
        collection: Collection;
        onEdit: () => void;
        onClear: () => void;
        onDelete: () => void;
    } = $props();
</script>

<div class="content-header">
    <div class="header-title">
        <h3>{collection.name}</h3>
        {#if collection.description}
            <p class="header-description">{collection.description}</p>
        {/if}
    </div>

    <div class="header-buttons">
        <Tooltip text="Edit collection name and description" position="bottom">
            <Button variant="transparent" iconOnly onclick={onEdit} ariaLabel="Edit collection name and description">
                <IconEdit size={25} color="var(--primary-light)" />
            </Button>
        </Tooltip>
        <Tooltip text="Remove all images from collection" position="bottom">
            <Button variant="transparent" iconOnly onclick={onClear} ariaLabel="Remove all images from collection">
                <IconPhotoX size={25} color="var(--primary-warn)" />
            </Button>
        </Tooltip>
        <Tooltip text="Delete collection" position="bottom">
            <Button variant="transparent" iconOnly onclick={onDelete} ariaLabel="Delete collection">
                <IconTrash size={25} color="var(--primary-danger)" />
            </Button>
        </Tooltip>
    </div>
</div>

<style>
    .content-header {
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding: 16px 84px 16px 32px;
        border-bottom: var(--border-small) solid var(--primary-dark);
        gap: 12px;
        height: 75px;
    }

    .header-title {
        flex: 1;
        min-width: 0;
    }

    .content-header h3 {
        margin-bottom: 4px;
        color: var(--primary-very-light);
        font-size: var(--font-large);
        font-weight: 600;
    }

    .header-description {
        font-size: var(--font-small);
        color: var(--primary-very-light);
        line-height: 1.3;
    }

    .header-buttons {
        display: flex;
        align-items: center;
        gap: 6px;
        flex-shrink: 0;
    }
</style>