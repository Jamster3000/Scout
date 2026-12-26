<script lang="ts">
    import type {SettingDef} from "#lib/types/settings.ts";
    import {appSettings} from "#lib/stores/settingsStore.ts";
    import SettingRow from "#components/app/modal/settings/SettingRow.svelte";

    let {title, defs}: {title: string; defs: SettingDef[]} = $props();
</script>

<section class="panel">
    <h3 class="panel-title">{title}</h3>

    <div class="panel-group">
        {#each defs as def (def.key)}
            <SettingRow {def} value={$appSettings[def.key] ?? def.default} />
        {:else}
            <p class="empty">Nothing to configure here yet.</p>
        {/each}
    </div>
</section>

<style>
    .panel {
        display: flex;
        flex-direction: column;
        gap: 16px;
    }

    .panel-title {
        margin: 0;
        font-family: var(--secondary-font);
        font-size: var(--font-xlarge);
        font-weight: bold;
        letter-spacing: 1px;
        color: var(--text-color);
    }

    .panel-group {
        border: var(--border-small) solid var(--primary-dark);
        border-radius: 10px;
        background: var(--scrim-faint);
        overflow: hidden;
    }

    .panel-group :global(.row + .row) {
        border-top: var(--border-small) solid var(--primary-dark);
    }

    .empty {
        padding: 20px;
        margin: 0;
        color: var(--primary-very-light);
        font-size: var(--font-small);
    }
</style>