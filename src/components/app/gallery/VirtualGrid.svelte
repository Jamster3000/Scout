<script lang="ts">
    import type {Snippet} from "svelte";
    import type {Hit} from "#lib/types/search";
    import {computeLayout, type GridLayout, type LayoutMode, minColumnWidth, visibleIndices,} from "#lib/galleryLayout";

    let {
        items,
        mode,
        scroller,
        onBackgroundClick,
        card,
    }: {
        items: Hit[];
        mode: LayoutMode;
        scroller: HTMLElement | undefined;
        onBackgroundClick?: () => void;
        card: Snippet<[number, number, number, number, number]>;
    } = $props();

    const OVERSCAN = 1.5;
    const STEP = 240;
    const MIN_PAD = 600;

    let gridEl = $state<HTMLDivElement>();
    let width = $state(0);
    let viewHeight = $state(0);
    let gridTop = 0;
    let viewTop = $state(0);

    let minCol = $derived(minColumnWidth(width > 0 ? window.innerWidth : 1024));

    let cache: { key: string; layout: GridLayout } | null = null;

    let layout = $derived.by(() => {
        const key = `${items.length}|${items[0]?.[0] ?? ""}|${items.at(-1)?.[0] ?? ""}|${mode}|${width}|${minCol}`;
        if (cache?.key !== key) {
            cache = {
                key,
                layout: computeLayout(items.length, (i) => items[i][2], width, mode, minCol),
            };
        }
        return cache.layout;
    });

    let visible = $derived.by(() => {
        const pad = Math.max(MIN_PAD, viewHeight * OVERSCAN);
        return visibleIndices(layout, viewTop - pad, viewTop + viewHeight + pad);
    });

    let geometryFrame = 0;

    function measureGeometry() {
        cancelAnimationFrame(geometryFrame);
        geometryFrame = requestAnimationFrame(() => {
            if (!gridEl || !scroller) return;
            gridTop = gridEl.offsetTop;
            viewHeight = scroller.clientHeight;
            width = gridEl.clientWidth;
            updateScroll();
        });
    }

    function updateScroll() {
        if (!scroller) return;
        const raw = Math.max(0, scroller.scrollTop - gridTop);
        const stepped = Math.floor(raw / STEP) * STEP;
        if (stepped !== viewTop) viewTop = stepped;
    }

    $effect(() => {
        if (!scroller) return;
        scroller.addEventListener("scroll", updateScroll, {passive: true});
        window.addEventListener("resize", measureGeometry);
        measureGeometry();
        return () => {
            scroller.removeEventListener("scroll", updateScroll);
            window.removeEventListener("resize", measureGeometry);
            cancelAnimationFrame(geometryFrame);
        };
    });

    $effect(() => {
        if (!gridEl) return;
        const observer = new ResizeObserver(() => measureGeometry());
        observer.observe(gridEl);
        return () => observer.disconnect();
    });
</script>

<div
        class="grid-area"
        bind:this={gridEl}
        style:height="{layout.totalHeight}px"
        onclick={onBackgroundClick}
        role="presentation"
>
    {#each visible as i (items[i][0])}
        {@render card(i, layout.xs[i], layout.ys[i], layout.ws[i], layout.hs[i])}
    {/each}
</div>

<style>
    .grid-area {
        position: relative;
        width: 100%;
        flex-shrink: 0;
    }
</style>