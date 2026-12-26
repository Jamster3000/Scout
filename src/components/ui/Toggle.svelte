<script lang="ts">
	import type {Snippet} from "svelte";

	let {
        checked = $bindable(false),
        id = undefined,
        name = undefined,
        disabled = false,
        label = "",
        hint = "",
        size = "medium",
        ariaLabel = "",
        onchange,
        children,
    }: {
        checked?: boolean;
        id?: string;
        name?: string;
        disabled?: boolean;
        label?: string;
        hint?: string;
        size?: "small" | "medium";
        ariaLabel?: string;
        onchange?: (checked: boolean) => void;
        children?: Snippet;
    } = $props();

    function handleChange(event: Event & { currentTarget: HTMLInputElement }) {
        const next = event.currentTarget.checked;
        checked = next;
        onchange?.(next);
    }
</script>

<label class={[['toggle ', size].join(''), { disabled }]}>
    <input
            type="checkbox"
            {id}
            {name}
            {disabled}
            checked={checked}
            aria-label={ariaLabel || label || undefined}
            onchange={handleChange}
    />
    <span class="track" aria-hidden="true">
		<span class="thumb"></span>
	</span>

    {#if label || hint || children}
		<span class="copy">
			{#if label}
				<span class="label">{label}</span>
			{/if}
            {#if hint}
				<span class="hint">{hint}</span>
			{/if}
            {#if children}
				{@render children()}
			{/if}
		</span>
    {/if}
</label>

<style>
    .toggle {
        display: inline-flex;
        align-items: flex-start;
        gap: 12px;
        cursor: pointer;
        user-select: none;
        position: relative;
    }

    .toggle.disabled {
        opacity: 0.45;
        cursor: not-allowed;
    }

    input {
        position: absolute;
        opacity: 0;
        width: 100%;
        height: 100%;
        margin: 0;
        cursor: inherit;
        z-index: 1;
    }

    .track {
        position: relative;
        flex-shrink: 0;
        border-radius: 999px;
        background: var(--header-background);
        border: var(--border-small) solid var(--primary-dark);
        transition: background-color 0.25s ease, border-color 0.25s ease;
    }

    .medium .track {
        width: 36px;
        height: 20px;
    }

    .small .track {
        width: 32px;
        height: 18px;
    }

    .thumb {
        position: absolute;
        top: 50%;
        left: 2px;
        transform: translateY(-50%);
        border-radius: 50%;
        background: var(--primary-very-light);
        box-shadow: var(--shadow-soft);
        transition: transform 0.25s ease, background-color 0.25s ease;
    }

    .medium .thumb {
        width: 14px;
        height: 14px;
    }

    .small .thumb {
        width: 12px;
        height: 12px;
    }

    input:checked ~ .track {
        background: var(--primary);
        border-color: var(--primary);
    }

    input:checked ~ .track .thumb {
        background: var(--text-color);
    }

    .medium input:checked ~ .track .thumb {
        transform: translate(16px, -50%);
    }

    .small input:checked ~ .track .thumb {
        transform: translate(14px, -50%);
    }

    input:focus-visible ~ .track {
        outline: none;
        border-color: var(--primary-light);
        box-shadow: 0 0 0 3px var(--primary-focus-ring);
    }

    .copy {
        display: flex;
        flex-direction: column;
        gap: 2px;
        min-width: 0;
    }

    .label {
        font-size: var(--font-small);
        color: var(--text-color);
        font-weight: 500;
        line-height: 1.3;
    }

    .hint {
        font-size: var(--font-xsmall);
        color: var(--primary-very-light);
        line-height: 1.35;
    }

    .small {
        align-items: center;
        gap: 6px;
    }

    .small .label {
        font-size: var(--font-xsmall);
        letter-spacing: 1px;
        color: var(--primary-very-light);
    }
</style>
