<script lang="ts">
    import {fade, fly} from "svelte/transition";
    import {quintOut} from "svelte/easing";
    import type {Snippet} from "svelte";

    let {
        isOpen = false,
        onclose = undefined,
        children
    }: {
        isOpen?: boolean;
        onclose?: (() => void) | undefined;
        children?: Snippet;
    } = $props();

    let dialogElement = $state<HTMLDialogElement>();

    function handleCloseClick() {
        onclose?.();
    }

    function handleKeyDown(e: KeyboardEvent) {
        if (e.key === "Escape") {
            e.preventDefault();
            handleCloseClick();
        }
    }

    $effect(() => {
        if (isOpen && dialogElement && !dialogElement.open) {
            dialogElement.show();
        }
    });
</script>

{#if isOpen}
    <dialog
            bind:this={dialogElement}
            class="dialog-backdrop"
            data-testid="popup-backdrop"
            onkeydown={handleKeyDown}
            transition:fade={{ duration: 200 }}
    >
        <div
                class="dialog-container"
                transition:fly={{ y: 20, duration: 250, easing: quintOut }}
        >
            <div class="content-wrapper">
                {#if children}
                    {@render children()}
                {/if}
            </div>
        </div>
    </dialog>
{/if}

<style>
    dialog.dialog-backdrop {
        box-sizing: border-box;
        position: fixed;
        left: 0;
        right: 0;
        top: 0;
        bottom: 0;
        width: 100%;
        height: auto;
        max-width: 100%;
        max-height: 100%;
        padding: 0;
        margin: 0;
        border: none;
        background: var(--overlay-dim);
        z-index: 1000;
    }

    dialog.dialog-backdrop::backdrop {
        display: none;
    }

    .dialog-container {
        box-sizing: border-box;
        width: 100%;
        height: 100%;
        position: relative;
        background: transparent;
        padding-block: max(var(--page-padding), var(--titlebar-height));
        padding-inline: var(--page-padding);
        margin: 0;
        overflow: auto;
        display: flex;
    }

    .content-wrapper {
        position: relative;
        width: 100%;
        margin: auto;
        display: flex;
        justify-content: center;
        max-height: 100%;
        overflow-y: auto;
    }
</style>