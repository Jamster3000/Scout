<script lang="ts">
    import type {Snippet} from "svelte";

    let {
        href = undefined,
        variant = "primary",
        type = "button",
        disabled = false,
        form = undefined,
        fontSize = "medium",
        iconOnly = false,
        ariaLabel = "",
        title = "",
        children,
        onclick
    }: {
        href?: string;
        variant?: "primary" | "secondary" | "transparent" | "danger";
        type?: "button" | "submit";
        disabled?: boolean;
        form?: string;
        fontSize?: "xsmall" | "small" | "medium" | "large" | "xlarge";
        iconOnly?: boolean;
        ariaLabel?: string;
        title?: string;
        children?: Snippet;
        onclick?: (event: MouseEvent) => void;
    } = $props();
</script>

{#if href}
    <a
            {href}
            class="btn keep-white {variant} {fontSize}"
            class:disabled
            class:iconOnly
            aria-label={ariaLabel || "Link"}
            title={title}
    >
       <span class="btn-text">
          {#if children}
             {@render children()}
          {/if}
       </span>
    </a>
{:else}
    <button
            {type}
            {disabled}
            {form}
            class="btn keep-white {variant} {fontSize}"
            title={title}
            class:iconOnly
            {onclick}
            aria-label={ariaLabel || "Button"}
    >
       <span class="btn-text">
          {#if children}
             {@render children()}
          {/if}
       </span>
    </button>
{/if}

<style>
    .btn {
        display: inline-flex;
        align-items: center;
        justify-content: center;
        gap: 6px;
        padding: 8px 16px;
        border-radius: 7px;
        font-weight: 600;
        font-family: var(--main-font);
        text-decoration: none;
        border: var(--border-small) solid var(--primary-dark);
        cursor: pointer;
        transition: all 0.2s;
    }

    .btn.iconOnly {
        padding: 8px;
        border-radius: 7px;
    }

    .btn-text {
        display: inline-flex;
        align-items: center;
        gap: 6px;
    }

    /* Primary Variant matching Settings component style */
    .primary {
        background: var(--primary);
        color: #ffffff;
        border-color: var(--primary);
        box-shadow: 0 2px 4px rgba(0, 0, 0, 0.2);
    }

    .primary:hover:not(.disabled):not(:disabled) {
        background: color-mix(in srgb, var(--primary) 88%, black);
        border-color: color-mix(in srgb, var(--primary) 88%, black);
        box-shadow: 0 4px 8px rgba(0, 0, 0, 0.25);
    }

    .primary:active:not(.disabled):not(:disabled) {
        background: color-mix(in srgb, var(--primary) 80%, black);
        border-color: color-mix(in srgb, var(--primary) 80%, black);
        box-shadow: inset 0 1px 2px rgba(0, 0, 0, 0.15);
        transform: scale(0.99);
    }

    .primary:focus-visible {
        outline: none;
        border-color: var(--primary-light);
    }

    /* Secondary Variant */
    .secondary {
        background: var(--header-background);
        color: var(--primary-light);
        border: var(--border-small) solid var(--primary-dark);
    }

    .secondary:hover:not(.disabled):not(:disabled) {
        border-color: var(--primary);
        color: var(--primary-light);
    }

    .secondary:active:not(.disabled):not(:disabled) {
        transform: scale(0.99);
    }

    .secondary:focus-visible {
        outline: none;
        border-color: var(--primary);
    }

    /* Transparent Variant (matches custom select / toggle buttons) */
    .transparent {
        background: transparent;
        color: var(--text-color);
        border: var(--border-small) solid var(--primary-dark);
    }

    .transparent:hover:not(.disabled):not(:disabled) {
        border-color: var(--primary);
        background: rgba(124, 58, 237, 0.1);
    }

    .transparent:active:not(.disabled):not(:disabled) {
        transform: scale(0.99);
    }

    .transparent:focus-visible {
        outline: none;
        border-color: var(--primary);
    }

    /* Danger Variant (matches Clear Database button style) */
    .danger {
        background: var(--primary-danger);
        color: #ffffff;
        border-color: var(--primary-danger);
        box-shadow: 0 2px 4px rgba(0, 0, 0, 0.2);
    }

    .danger:hover:not(.disabled):not(:disabled) {
        background: color-mix(in srgb, var(--primary-danger) 88%, black);
        border-color: color-mix(in srgb, var(--primary-danger) 88%, black);
    }

    .danger:active:not(.disabled):not(:disabled) {
        transform: scale(0.99);
    }

    .danger:focus-visible {
        outline: none;
        border-color: var(--primary-light-danger);
    }

    .btn:disabled,
    .btn.disabled {
        opacity: 0.55;
        cursor: not-allowed;
    }

    .xsmall {
        font-size: var(--font-xsmall);
    }
    .small {
        font-size: var(--font-small);
    }
    .medium {
        font-size: var(--font-medium);
    }
    .large {
        font-size: var(--font-large);
    }
    .xlarge {
        font-size: var(--font-xlarge);
    }
</style>