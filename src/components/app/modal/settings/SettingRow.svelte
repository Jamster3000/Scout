<script lang="ts">
    import type {SettingDef} from "#lib/types/settings.ts";
    import * as api from "#lib/api/index.ts";
    import {saveSetting} from "#lib/stores/settingsStore.ts";
    import {modals} from "#lib/stores/modalStore.ts";
    import Button from "#components/ui/Button.svelte";
    import Input from "#components/ui/Input.svelte";
    import Toggle from "#components/ui/Toggle.svelte";

    let {def, value}: {def: SettingDef; value: string} = $props();

    let draft = $state("");
    let error = $state<string | null>(null);

    $effect(() => {
        draft = value;
    });

    let dirty = $derived(def.after_change !== undefined && draft !== value);

    async function save(next: string) {
        error = null;
        try {
            await saveSetting(def.key, next);
        } catch (e) {
            error = String(e);
        }
    }

    function commit(e: Event) {
        if (def.after_change) return;
        save((e.currentTarget as HTMLInputElement).value);
    }

    function discard() {
        draft = value;
        error = null;
    }

    async function regenerate() {
        if (!dirty) return;

        const size = String(draft);
        const n = Number(size);
        if (!Number.isInteger(n) || (def.min !== undefined && n < def.min) || (def.max !== undefined && n > def.max)) {
            error = `${def.label} must be between ${def.min} and ${def.max}`;
            return;
        }

        modals.close("settings");

        try {
            await api.regenerateThumbnails(n);
            await saveSetting(def.key, size);
        } catch (e) {
            console.error("Thumbnail regeneration failed:", e);
        }
    }
</script>

<div class="row">
    <div class="text">
        <span class="label">{def.label}</span>
        {#if def.description}
            <span class="hint">{def.description}</span>
        {/if}
        {#if error}
            <span class="error" role="alert">{error}</span>
        {/if}
        {#if dirty}
            <div class="action">
                <Button variant="primary" fontSize="small" onclick={regenerate}>
                    Regenerate thumbnails at {draft}px
                </Button>
                <Button variant="secondary" fontSize="small" onclick={discard}>Cancel</Button>
            </div>
        {/if}
    </div>

    <div class="control">
        {#if def.type === "bool"}
            <Toggle size="medium" checked={value === "1"} ariaLabel={def.label} onchange={(on: boolean) => save(on ? "1" : "0")} />
        {:else if def.type === "enum"}
            <select class="select" {value} aria-label={def.label} onchange={(e) => save(e.currentTarget.value)}>
                {#each def.options ?? [] as option (option)}
                    <option value={option}>{option}</option>
                {/each}
            </select>
        {:else}
            <Input
                    type={def.type === "int" ? "number" : "text"}
                    value={draft}
                    oninput={(e: Event) => (draft = (e.currentTarget as HTMLInputElement).value)}
                    min={def.min}
                    max={def.max}
                    step={def.step}
                    ariaLabel={def.label}
                    onblur={(e: FocusEvent) => commit(e)}
                    onkeydown={(e: KeyboardEvent) => {
						if (e.key === "Enter") commit(e);
					}}
            />
        {/if}
    </div>
</div>

<style>
    .row {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 32px;
        padding: 36px 20px;
    }

    .text {
        display: flex;
        flex-direction: column;
        gap: 4px;
        min-width: 0;
    }

    .label {
        font-size: var(--font-medium);
        font-weight: 500;
        color: var(--text-color);
    }

    .hint {
        font-size: var(--font-small);
        color: var(--primary-very-light);
        line-height: 1.4;
    }

    .error {
        font-size: var(--font-small);
        color: var(--primary-danger);
    }

    .control {
        flex-shrink: 0;
        width: 200px;
        display: flex;
        justify-content: flex-end;
    }

    .control :global(.field) {
        width: 100%;
    }

    .select {
        width: 100%;
        padding: 8px 12px;
        background: var(--background);
        border: var(--border-small) solid var(--primary-dark);
        border-radius: 7px;
        color: var(--text-color);
        font-family: var(--main-font);
        font-size: var(--font-medium);
        cursor: pointer;
    }

    .select:focus-visible {
        outline: none;
        border-color: var(--primary);
        box-shadow: 0 0 0 3px var(--primary-focus-ring);
    }

    .action {
        margin-top: 8px;
    }
</style>