<script lang="ts">
    import {convertFileSrc} from "@tauri-apps/api/core";
    import {thumbUrl} from "#lib/thumbs.ts";
    import {selectionStore} from "#lib/stores/selectionStore.ts";
    import {handleCardClick, openCardMenu} from "#lib/selection.ts";

    let {
        path,
        score,
        thumb,
        index,
        x,
        y,
        w,
        h,
    }: {
        path: string;
        score: number;
        thumb: Uint8Array | null;
        index: number;
        x: number;
        y: number;
        w: number;
        h: number;
    } = $props();

    let name = $derived(path.split("\\").pop());
    let flash = $derived($selectionStore.feedbackFlash.get(path));
    let src = $derived(thumbUrl(path, thumb) ?? convertFileSrc(path));

    let selected = $derived(
        $selectionStore.selectedPaths.has(path) ||
        $selectionStore.contextMenu?.path === path
    );
    let deleting = $derived($selectionStore.deletingPaths.has(path));
    let flashClass = $derived(
        flash === "correct" ? "flash-correct" :
            flash === "incorrect" ? "flash-incorrect" :
                flash === "collection" ? "flash-collection" : null
    );
</script>

<button
        class={["card", flashClass, { selected, deleting }]}
        style="left: {x}px; top: {y}px; width: {w}px; height: {h}px; --i: {Math.min(index, 40)};"
        onclick={(e: MouseEvent) => {
            e.stopPropagation();
            handleCardClick(e, path, index);
        }}
        oncontextmenu={(e: MouseEvent) => openCardMenu(e, path, index)}
>
    <img
            {src}
            alt={name}
            decoding="async"
            fetchpriority={index < 12 ? "high" : "auto"}
    />
    <span class="card-overlay">
        <span class="card-name">{name}</span>
        <span class="card-score">{(score * 100).toFixed(1)}%</span>
    </span>
</button>

<style>
    .card {
        position: absolute;
        border-radius: 10px;
        border: var(--border-small) solid var(--primary-dark);
        overflow: hidden;
        cursor: pointer;
        background: var(--primary-dark);
        padding: 0;
        transition:
                border-color 0.2s,
                transform 0.2s,
                box-shadow 0.2s;
    }

    .card:hover {
        border-color: var(--primary);
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(124, 58, 237, 0.18);
    }

    .card img {
        width: 100%;
        height: 100%;
        object-fit: cover;
        display: block;
    }

    .card-overlay {
        position: absolute;
        bottom: 0;
        left: 0;
        right: 0;
        padding: 24px 10px 10px;
        background: linear-gradient(transparent, rgba(8, 8, 16, 0.94));
        display: flex;
        justify-content: space-between;
        align-items: flex-end;
        opacity: 0;
        transition: opacity 0.2s;
    }

    .card:hover .card-overlay {
        opacity: 1;
    }

    .card-name {
        font-size: 11px;
        color: var(--primary-light);
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
        max-width: 70%;
    }

    .card-score {
        font-size: 11px;
        color: var(--primary-light);
        font-family: var(--font-secondary), serif;
        font-weight: 600;
    }

    .card.selected {
        border-color: var(--primary);
        box-shadow:
                0 0 0 2px rgba(124, 58, 237, 0.4),
                0 6px 20px rgba(124, 58, 237, 0.25);
    }

    .card.selected img {
        filter: brightness(0.85) saturate(0.9);
    }

    .card.selected::after {
        content: "";
        position: absolute;
        inset: 0;
        background: rgba(124, 58, 237, 0.12);
        pointer-events: none;
        border-radius: 10px;
    }

    @keyframes flash-correct {
        0% {
            box-shadow:
                    0 0 0 3px rgba(74, 222, 128, 0.9),
                    0 0 20px rgba(74, 222, 128, 0.5);
            border-color: #4ade80;
        }
        100% {
            box-shadow: none;
            border-color: #1e1c38;
        }
    }

    @keyframes flash-incorrect {
        0% {
            box-shadow:
                    0 0 0 3px rgba(248, 113, 113, 0.9),
                    0 0 20px rgba(248, 113, 113, 0.5);
            border-color: #f87171;
        }
        100% {
            box-shadow: none;
            border-color: #1e1c38;
        }
    }

    @keyframes flash-collection {
        0% {
            box-shadow:
                    0 0 0 5px rgba(139, 92, 246, 1),
                    0 0 30px rgba(139, 92, 246, 0.7);
            border-color: #c4b5fd;
            transform: scale(1.02);
        }
        50% {
            box-shadow:
                    0 0 0 5px rgba(167, 139, 250, 0.5),
                    0 0 20px rgba(139, 92, 246, 0.4);
        }
        100% {
            box-shadow: none;
            border-color: #1e1c38;
            transform: scale(1);
        }
    }

    .card.flash-correct {
        animation: flash-correct 1.5s ease-out forwards;
    }

    .card.flash-incorrect {
        animation: flash-incorrect 1.5s ease-out forwards;
    }

    .card.flash-collection {
        animation: flash-collection 0.8s cubic-bezier(0.34, 1.56, 0.64, 1) forwards;
    }

    @keyframes card-delete {
        0% {
            box-shadow:
                    0 0 0 3px rgba(248, 113, 113, 0.9),
                    0 0 20px rgba(248, 113, 113, 0.5);
            border-color: #f87171;
            opacity: 1;
            transform: scale(1);
        }
        60% {
            box-shadow: 0 0 0 3px rgba(248, 113, 113, 0.5);
            border-color: #f87171;
            opacity: 0.6;
            transform: scale(0.96);
        }
        100% {
            opacity: 0;
            transform: scale(0.92);
        }
    }

    .card.deleting {
        animation: card-delete 0.5s ease-out forwards;
        pointer-events: none;
    }
</style>
