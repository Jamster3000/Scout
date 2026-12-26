<script lang="ts">
    import type {Folder} from "#lib/types/folder";
    import {basename, formatDate, plural} from "#lib/format";
    import {IconChevronRight, IconPhoto, IconTrash, IconTrashX} from "@tabler/icons-svelte-runes";
    import Button from "#components/ui/Button.svelte";
    import Toggle from "#components/ui/Toggle.svelte";
    import Tooltip from "#components/ui/Tooltip.svelte";

    type DetailRow = {
        label: string;
        value: string;
        title?: string;
        accent?: boolean;
        green?: boolean;
        dim?: boolean;
    };

    let {
        folder,
        expanded,
        onToggleExpand,
        onAutoIndexChange,
        onUnindex,
        onDelete,
    }: {
        folder: Folder;
        expanded: boolean;
        onToggleExpand: () => void;
        onAutoIndexChange: (enabled: boolean) => void;
        onUnindex: () => void;
        onDelete: () => void;
    } = $props();

    let count = $derived(folder.image_count ?? 0);
    let countLabel = $derived(`${count} ${plural(count, "image")}`);

    let rows: DetailRow[] = $derived([
        {label: "Full path", value: folder.path},
        {label: "Last indexed", value: formatDate(folder.last_indexed)},
        {label: "Images indexed", value: countLabel, accent: true},
        ...(folder.last_image_path
            ? [{label: "Most recently indexed", value: basename(folder.last_image_path), title: folder.last_image_path, dim: true}]
            : []),
        {
            label: "Auto-index",
            value: folder.auto_index ? "Enabled — watching for new images" : "Disabled",
            green: folder.auto_index,
            dim: !folder.auto_index,
        },
    ]);
</script>

<div class="folder-card" class:expanded>
    <div class="folder-row">
        <Tooltip text={expanded ? "Collapse folder details" : "Expand folder details"}>
            <Button
                    variant="transparent"
                    ariaLabel={expanded ? "Collapse" : "Expand"}
                    onclick={onToggleExpand}
                    type="button"
                    fontSize="xsmall"
                    iconOnly={true}
            >
                <IconChevronRight size={18} class={expanded ? "chevron open" : "chevron"} />
            </Button>
        </Tooltip>

        <div class="folder-info">
            <Tooltip text={folder.path} position="bottom">
                <span class="folder-name">{basename(folder.path)}</span>
            </Tooltip>
            <span class="folder-path" title={folder.path}>{folder.path}</span>
        </div>

        <div class="folder-stats">
            <Tooltip text={`${countLabel} indexed in this folder`}>
                <span class="stat-pill"><IconPhoto size={20} /> {count}</span>
            </Tooltip>
        </div>

        <div class="folder-controls">
            <Tooltip text="Automatically index new images added to this folder on startup">
                <Toggle size="medium" label="Auto" checked={folder.auto_index} onchange={onAutoIndexChange} />
            </Tooltip>

            <Tooltip text="Remove all images from index (files stay on disk)" position="left">
                <Button variant="transparent" ariaLabel="Remove all images from index" onclick={onUnindex} iconOnly={true}>
                    <IconTrash size={20} color="var(--primary-warn)" />
                </Button>
            </Tooltip>

            <Tooltip text="Delete all image files from disk permanently" position="left">
                <Button variant="transparent" ariaLabel="Delete all image files from disk" onclick={onDelete} iconOnly={true}>
                    <IconTrashX size={20} color="var(--primary-danger)" />
                </Button>
            </Tooltip>
        </div>
    </div>

    {#if expanded}
        <div class="folder-details">
            {#each rows as row (row.label)}
                <div class="detail-row">
                    <span class="detail-label">{row.label}</span>
                    <span
                            class="detail-value"
                            class:accent={row.accent}
                            class:green={row.green}
                            class:dim={row.dim}
                            title={row.title}
                    >
						{row.value}
					</span>
                </div>
            {/each}
        </div>
    {/if}
</div>

<style>
    .folder-card {
        background: var(--scrim-faint);
        border: var(--border-small) solid var(--primary-dark);
        border-radius: 10px;
        overflow: hidden;
        transition: border-color 0.2s;
    }

    .folder-row {
        display: flex;
        align-items: center;
        gap: 12px;
        padding: 12px 16px;
    }

    :global(.chevron) {
        transition: transform 0.2s ease;
    }

    :global(.chevron.open) {
        transform: rotate(90deg);
    }

    .folder-info {
        flex: 1;
        min-width: 0;
        display: flex;
        flex-direction: column;
        gap: 8px;
    }

    .folder-name {
        font-size: var(--font-small);
        color: var(--text-color);
        font-weight: 500;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
    }

    .folder-path {
        font-size: var(--font-xsmall);
        color: var(--primary-very-light);
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
    }

    .folder-stats {
        flex-shrink: 0;
    }

    .stat-pill {
        display: flex;
        align-items: center;
        gap: 6px;
        font-size: var(--font-small);
        color: var(--primary-very-light);
        background: var(--primary-dark);
        border: var(--border-small) solid var(--primary-dark);
        padding: 4px 10px;
        border-radius: 12px;
    }

    .folder-controls {
        display: flex;
        align-items: center;
        gap: 10px;
        flex-shrink: 0;
    }

    .folder-details {
        border-top: var(--border-small) solid var(--primary-dark);
        padding: 12px 16px 16px 48px;
        display: flex;
        flex-direction: column;
        gap: 10px;
        background: var(--scrim-mid);
    }

    .detail-row {
        display: flex;
        align-items: flex-start;
        gap: 16px;
        font-size: var(--font-small);
    }

    .detail-label {
        color: var(--primary-very-light);
        min-width: 150px;
        flex-shrink: 0;
        padding-top: 1px;
        font-size: var(--font-xsmall);
        letter-spacing: 1px;
    }

    .detail-value {
        color: var(--text-color);
        flex: 1;
        word-break: break-all;
        line-height: 1.5;
    }

    .detail-value.accent {
        color: var(--primary-light);
    }

    .detail-value.green {
        color: var(--primary-success);
    }

    .detail-value.dim {
        color: var(--primary-very-light);
        opacity: 0.7;
    }

    @media (max-width: 700px) {
        .folder-path,
        .folder-stats {
            display: none;
        }

        .detail-label {
            min-width: 110px;
        }
    }
</style>