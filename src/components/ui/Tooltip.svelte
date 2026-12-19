<script lang="ts">
    import type {Snippet} from "svelte";
    import {tick} from "svelte";
    import {fade} from "svelte/transition";

    let {
        text = "",
        keybind = "",
        delay = 450,
        position = "top",
        children,
    }: {
        text?: string;
        keybind?: string;
        delay?: number;
        position?: "top" | "bottom" | "left" | "right";
        children?: Snippet;
    } = $props();

    let isVisible = $state(false);
    let timeoutId: ReturnType<typeof setTimeout>;

    const keys = $derived(keybind ? keybind.split("+").map(k => k.trim()) : []);

    let wrapperNode: HTMLDivElement | undefined = $state();
    let tooltipNode: HTMLElement | undefined = $state();
    let tooltipTop = $state(0);
    let tooltipLeft = $state(0);

    // The side actually used. Can differ from `position` when the preferred side is against an edge.
    let activePosition = $state<"top" | "bottom" | "left" | "right">("top");

    const EDGE_MARGIN = 12; // minimum gap between the tooltip and the viewport edge
    const GAP = 4; // distance between the tooltip and the target
    const OPPOSITE = { top: "bottom", bottom: "top", left: "right", right: "left" } as const;

    function clamp(value: number, min: number, max: number) {
        return Math.min(Math.max(value, min), Math.max(min, max));
    }

    function updatePosition() {
        if (!isVisible || !wrapperNode) return;

        const target = wrapperNode.firstElementChild as HTMLElement;
        if (!target) return;

        const rect = target.getBoundingClientRect();
        const tw = tooltipNode?.offsetWidth ?? 0;
        const th = tooltipNode?.offsetHeight ?? 0;
        const vw = window.innerWidth;
        const vh = window.innerHeight;

        // Does the tooltip fit on a given side without leaving the viewport?
        function hasRoom(side: "top" | "bottom" | "left" | "right") {
            if (side === "top") return rect.top - th - GAP >= EDGE_MARGIN;
            if (side === "bottom") return rect.bottom + th + GAP <= vh - EDGE_MARGIN;
            if (side === "left") return rect.left - tw - GAP >= EDGE_MARGIN;
            return rect.right + tw + GAP <= vw - EDGE_MARGIN;
        }

        // Use the preferred side, or flip to the opposite side if only that one has room
        let side = position;
        if (!hasRoom(side) && hasRoom(OPPOSITE[side])) {
            side = OPPOSITE[side];
        }
        activePosition = side;

        if (side === "top" || side === "bottom") {
            // Keep the horizontal centre far enough from both edges for the tooltip's full width
            const centreX = rect.left + rect.width / 2;
            tooltipTop = side === "top" ? rect.top : rect.bottom;
            tooltipLeft = clamp(centreX, EDGE_MARGIN + tw / 2, vw - EDGE_MARGIN - tw / 2);
        } else {
            // Keep the vertical centre far enough from both edges for the tooltip's full height
            const centreY = rect.top + rect.height / 2;
            tooltipTop = clamp(centreY, EDGE_MARGIN + th / 2, vh - EDGE_MARGIN - th / 2);
            tooltipLeft = side === "left" ? rect.left : rect.right;
        }
    }

    function recalculateOnChange() {
        // Use a small delay to allow DOM to settle
        requestAnimationFrame(() => {
            updatePosition();
        });
    }

    async function showTooltip() {
        clearTimeout(timeoutId);
        timeoutId = setTimeout(async () => {
            isVisible = true;
            // Wait for the tooltip to exist so its size can be measured
            await tick();
            updatePosition();
        }, delay);
    }

    function hideTooltip() {
        clearTimeout(timeoutId);
        isVisible = false;
    }

    // takes the tooltip out of the DOM hierarchy and puts it in the active dialogue or body level
    function portal(node: HTMLElement) {
        // Target the topmost open dialogue, or default to the body if no dialogue is open
        const openDialogs = document.querySelectorAll('dialog[open]');
        const target = openDialogs.length > 0 ? openDialogs[openDialogs.length - 1] : document.body;

        target.appendChild(node);
        tooltipNode = node;

        return {
            destroy() {
                if (node.parentNode) {
                    node.parentNode.removeChild(node);
                }
                tooltipNode = undefined;
            },
        };
    }

    // Recalculate tooltip position when DOM changes (modals opening/closing)
    $effect(() => {
        const observer = new MutationObserver(recalculateOnChange);
        observer.observe(document.body, {
            childList: true,
            subtree: false,
        });

        return () => {
            observer.disconnect();
        };
    });
</script>

<svelte:window onscrollcapture={updatePosition} onresize={updatePosition} />

<!-- svelte-ignore a11y_click_events_have_key_events -->
<!-- svelte-ignore a11y_no_static_element_interactions -->
<div
        bind:this={wrapperNode}
        class="tooltip-wrapper"
        onmouseenter={showTooltip}
        onmouseleave={hideTooltip}
        onfocusin={showTooltip}
        onfocusout={hideTooltip}
        onclick={hideTooltip}
>
    {#if children}{@render children()}{/if}
</div>

{#if isVisible && (text || keys.length)}
    <div
            use:portal
            class="tooltip {activePosition}"
            style="top: {tooltipTop}px; left: {tooltipLeft}px;"
            transition:fade={{ duration: 250 }}
    >
        {#if text}<span class="tooltip-text">{text}</span>{/if}
        {#if keys.length}
            <span class="tooltip-keys" aria-label="Shortcut: {keybind}">
                {#each keys as key, i (i)}
                    {#if i > 0}<span class="key-sep">+</span>{/if}
                    <kbd>{key}</kbd>
                {/each}
            </span>
        {/if}
    </div>
{/if}

<style>
    .tooltip-wrapper {
        display: contents;
    }

    .tooltip {
        display: flex;
        align-items: center;
        gap: 10px;
        position: fixed;
        background: color-mix(in srgb, var(--header-background) 88%, var(--primary) 12%);
        color: var(--text-color);
        padding: 12px 16px;
        border: var(--border-small) solid color-mix(in srgb, var(--primary) 55%, var(--primary-dark));
        border-radius: 6px;
        font-size: var(--font-xsmall);
        font-weight: bold;
        font-family: var(--main-font);
        white-space: normal;
        width: max-content;
        max-width: 320px;
        line-height: 1.4;
        pointer-events: none;
        z-index: 100000;
        box-shadow: var(--shadow-card), 0 0 0 1px var(--primary-tint-faint);
        backdrop-filter: blur(8px);
    }

    .tooltip-text {
        min-width: 0;
    }

    .tooltip-keys {
        display: inline-flex;
        align-items: center;
        gap: 3px;
        flex-shrink: 0;
        white-space: nowrap;
    }

    kbd {
        font-family: var(--main-font);
        font-size: 0.85em;
        font-weight: 600;
        padding: 2px 6px;
        border-radius: 4px;
        background: color-mix(in srgb, var(--text-color) 12%, transparent);
        border: var(--border-small) solid color-mix(in srgb, var(--text-color) 25%, transparent);
        border-bottom-width: var(--border-medium);
        line-height: 1.2;
    }

    .key-sep {
        opacity: 0.6;
        font-weight: normal;
    }

    .tooltip.top {
        transform: translate(-50%, calc(-100% - 4px));
    }

    .tooltip.bottom {
        transform: translate(-50%, 4px);
    }

    .tooltip.left {
        transform: translate(calc(-100% - 4px), -50%);
    }

    .tooltip.right {
        transform: translate(4px, -50%);
    }
</style>