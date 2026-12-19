<script lang="ts">
    import {IconX} from "@tabler/icons-svelte-runes";
    import Tooltip from "$components/ui/Tooltip.svelte";

    let {
        onclick = undefined,
        tooltipText = "Close",
        size = 28
    }: {
        onclick?: (() => void) | undefined;
        tooltipText?: string;
        size?: number;
    } = $props();

    //TODO: do we need a close button?
</script>

<div class="close-button-wrapper">
    <Tooltip text={tooltipText}>
        <button
                class="close-button"
                onclick={onclick}
                aria-label={tooltipText}
                type="button"
        >
            <IconX {size}/>
        </button>
    </Tooltip>
</div>

<style>
    .close-button-wrapper {
        position: absolute;
        top: 20px;
        right: 20px;
        z-index: 10;
    }

    .close-button {
        background: transparent;
        border: none;
        color: var(--text-color);
        cursor: pointer;
        padding: 4px;
        display: flex;
        align-items: center;
        justify-content: center;
        border-radius: 6px;
        transition: background 0.15s ease,
        border-color 0.15s ease;
    }

    .close-button:hover {
        background: rgba(124, 58, 237, 0.15);
        border-color: var(--primary);
    }

    .close-button:active {
        background: rgba(124, 58, 237, 0.25);
        border-color: var(--primary-light);
    }
</style>