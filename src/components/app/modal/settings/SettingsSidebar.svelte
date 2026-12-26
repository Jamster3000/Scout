<script lang="ts">
    import type {SettingCategory} from "#lib/types/settings";

    let {
        categories,
        activeId,
        onSelect,
    }: {
        categories: SettingCategory[];
        activeId: string;
        onSelect: (id: string) => void;
    } = $props();
</script>

<nav class="sidebar" aria-label="Settings categories">
    <span class="sidebar-title">Categories</span>

    {#each categories as category (category.id)}
        <button
                type="button"
                class="category"
                class:active={activeId === category.id}
                aria-current={activeId === category.id ? "page" : undefined}
                onclick={() => onSelect(category.id)}
        >
            {category.label}
        </button>
    {/each}
</nav>

<style>
    .sidebar {
        display: flex;
        flex-direction: column;
        gap: 2px;
        padding: 24px 12px;
        background: var(--background);
        border-right: var(--border-small) solid var(--primary-dark);
        border-radius: 12px 0 0 12px;
    }

    .sidebar-title {
        font-family: var(--secondary-font);
        font-size: var(--font-small);
        font-weight: 600;
        letter-spacing: 2px;
        text-transform: uppercase;
        color: var(--primary-very-light);
        padding: 0 12px 12px;
    }

    .category {
        position: relative;
        text-align: left;
        padding: 9px 12px;
        border: none;
        border-radius: 6px;
        background: transparent;
        color: var(--primary-very-light);
        font-family: var(--main-font);
        font-size: var(--font-medium);
        cursor: pointer;
        transition: background 0.15s, color 0.15s;
    }

    .category:hover {
        color: var(--text-color);
        background: var(--primary-tint-faint);
    }

    .category.active {
        color: var(--primary-light);
        background: var(--primary-tint-soft);
    }

    .category.active::before {
        content: "";
        position: absolute;
        left: 0;
        top: 8px;
        bottom: 8px;
        width: 2px;
        border-radius: 2px;
        background: var(--primary);
    }

    .category:focus-visible {
        outline: none;
        box-shadow: 0 0 0 2px var(--primary-focus-ring);
    }
</style>