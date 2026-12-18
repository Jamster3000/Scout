<script lang="ts">
	import {convertFileSrc} from "@tauri-apps/api/core";
	import {thumbUrl} from "$lib/thumbs";
	import {searchStore} from "$lib/stores/searchStore";
	import {appSettings} from "$lib/stores/settingsStore";
	import {selectionStore} from "$lib/stores/selectionStore";
	import {clearSelection, handleCardClick, openCardMenu} from "$lib/selection";
	import {handleGalleryScroll} from "$lib/search";
	import {appStore} from "$lib/stores/appStore";
	import Spinner from "$components/ui/Spinner.svelte";
	import Lightbox from "$components/app/Lightbox.svelte";
	import ContextMenu from "$components/app/ContextMenu.svelte";
	import type {Hit} from "$types/search";

	let {
		items = null,
		subtitle = null,
		showTotalSearchCount = true
	}: {
		items?: Hit[] | null;
		subtitle?: string | null;
		showTotalSearchCount?: boolean;
	} = $props();
	let displayResults = $derived(items ?? $searchStore.visibleResults);

	const GAP = 12;
	const MIN_COL_WIDTH = 200;

	let gridEl: HTMLDivElement | null = $state(null);
	let layout = $derived($appSettings.image_layout === "masonry" ? "masonry" : "grid");

	function clearMasonryStyles() {
		if (!gridEl) return;
		gridEl.style.height = "";
		gridEl.querySelectorAll<HTMLElement>(".card").forEach((card) => {
			card.style.position = "";
			card.style.left = "";
			card.style.top = "";
			card.style.width = "";
			card.style.height = "";
			card.style.aspectRatio = "";
		});
	}

	function layoutMasonry() {
		if (!gridEl || layout !== "masonry") return;

		const containerWidth = gridEl.clientWidth;
		const colCount = Math.max(
				1,
				Math.floor((containerWidth + GAP) / (MIN_COL_WIDTH + GAP)),
		);
		const colWidth = (containerWidth - GAP * (colCount - 1)) / colCount;
		const colHeights: number[] = new Array(colCount).fill(0);

		gridEl.querySelectorAll<HTMLElement>(".card").forEach((card, i) => {
			const ratio = displayResults[i]?.[2] ?? 1;
			const cardHeight = colWidth / ratio;
			const col = colHeights.indexOf(Math.min(...colHeights));

			card.style.position = "absolute";
			card.style.left = `${col * (colWidth + GAP)}px`;
			card.style.top = `${colHeights[col]}px`;
			card.style.width = `${colWidth}px`;
			card.style.height = `${cardHeight}px`;
			card.style.aspectRatio = "unset";

			colHeights[col] += cardHeight + GAP;
		});

		gridEl.style.height = `${Math.max(...colHeights)}px`;
	}

	function addCurrentImageToCollection() {
		const img = $selectionStore.selectedImage;
		if (!img) return;
		const { path } = img;
		selectionStore.update((s: any) => ({
			...s,
			selectedPaths: new Set([path]),
			contextMenu: {
				x: window.innerWidth / 2,
				y: window.innerHeight / 2,
				path,
			}
		}));
	}

	$effect(() => {
		if (layout !== "masonry" || !gridEl || displayResults.length === 0) {
			clearMasonryStyles();
			return;
		}
		const id = setTimeout(layoutMasonry, 0);
		return () => clearTimeout(id);
	});

	$effect(() => {
		if (!gridEl) return;
		const observer = new ResizeObserver(() => {
			if (layout === "masonry") layoutMasonry();
		});
		observer.observe(gridEl);
		return () => observer.disconnect();
	});
</script>

<main onscroll={handleGalleryScroll}>
	{#if showTotalSearchCount}
		<div class="count-bar">
			<span>{$appStore.count} images indexed</span>
			{#if displayResults.length > 0}
				<span class="result-count">{displayResults.length} results</span>
			{/if}
		</div>
	{/if}

	{#if displayResults.length === 0}
		<div class="empty">
			<div class="empty-radar">
				<Spinner large={true}/>
			</div>
			<p class="empty-text">
				{subtitle}
			</p>
		</div>
	{:else}
		<div
				class="grid"
				class:masonry={layout === "masonry"}
				onclick={clearSelection}
				role="presentation"
				bind:this={gridEl}
		>
			{#each displayResults as [path, score, , thumb, rawWebp], i (path)}
				{@const flash = $selectionStore.feedbackFlash.get(path)}
				{@const name = path.split("\\").pop()}
				<button
						class="card"
						class:selected={$selectionStore.selectedPaths.has(path) || $selectionStore.contextMenu?.path === path}
						class:flash-correct={flash === "correct"}
						class:flash-incorrect={flash === "incorrect"}
						class:flash-collection={flash === "collection"}
						class:deleting={$selectionStore.deletingPaths.has(path)}
						style:--i={Math.min(i, 40)}
						onclick={(e: MouseEvent) => {
						e.stopPropagation();
						handleCardClick(e, path, i, rawWebp);
					}}
						oncontextmenu={(e: MouseEvent) => openCardMenu(e, path, i)}
				>
					<img
							src={thumbUrl(path, thumb) ?? convertFileSrc(path)}
							alt={name}
							loading="lazy"
							decoding="async"
							fetchpriority={i < 12 ? "high" : "auto"}
					/>
					<span class="card-overlay">
						<span class="card-name">{name}</span>
						<span class="card-score">{(score * 100).toFixed(1)}%</span>
					</span>
				</button>
			{/each}
		</div>
	{/if}
</main>

{#if $selectionStore.selectedImage}
	<Lightbox
			imagePath={$selectionStore.selectedImage.path}
			score={$selectionStore.selectedImage.score}
			rawPreview={$selectionStore.selectedImage.rawPreview}
			onClose={() => selectionStore.update((s: any) => ({ ...s, selectedImage: null }))}
			onAddToCollection={addCurrentImageToCollection}
	/>
{/if}

<ContextMenu />

<style>
	main {
		flex: 1;
		overflow-y: auto;
		padding: 0 24px 24px;
		display: flex;
		flex-direction: column;
	}

	main::-webkit-scrollbar {
		width: 5px;
	}

	main::-webkit-scrollbar-track {
		background: transparent;
	}

	main::-webkit-scrollbar-thumb {
		background: var(--primary-dark);
		border-radius: 3px;
	}

	.count-bar {
		display: flex;
		justify-content: space-between;
		align-items: center;
		padding: 9px 0;
		font-size: 11px;
		color: var(--primary-light);
		letter-spacing: 1px;
		border-bottom: var(--border-small) solid var(--primary-dark);
		margin-bottom: 16px;
		flex-shrink: 0;
	}

	.result-count {
		color: var(--primary);
	}

	.empty {
		display: flex;
		flex-direction: column;
		align-items: center;
		justify-content: center;
		flex: 1;
		gap: 28px;
	}

	.empty-radar {
		position: relative;
		width: 140px;
		height: 140px;
		display: flex;
		align-items: center;
		justify-content: center;
	}

	.empty-text {
		color: var(--primary-very-light);
		font-size: 13px;
		letter-spacing: 1px;
	}

	.grid {
		display: grid;
		grid-template-columns: repeat(auto-fill, minmax(200px, 1fr));
		gap: 12px;
	}

	.grid.masonry {
		display: block;
		position: relative;
	}

	.card {
		position: relative;
		aspect-ratio: 1;
		border-radius: 10px;
		border: var(--border-small) solid var(--primary-dark);
		overflow: hidden;
		cursor: pointer;
		background: var(--primary-dark);
		padding: 0;
		animation: card-appear 0.25s ease-out both;
		animation-delay: calc(var(--i, 0) * 15ms);
		transition:
				border-color 0.2s,
				transform 0.2s,
				box-shadow 0.2s;
	}

	@keyframes card-appear {
		from {
			opacity: 0;
			transform: translateY(10px) scale(0.97);
		}
		to {
			opacity: 1;
			transform: none;
		}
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
		font-family: var(--font-secondary),serif;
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
		animation: flash-collection 0.8s cubic-bezier(0.34, 1.56, 0.64, 1)
		forwards;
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

	@media (max-width: 680px) {
		.grid {
			grid-template-columns: repeat(auto-fill, minmax(140px, 1fr));
			gap: 8px;
		}
		main {
			padding: 0 12px 12px;
		}
	}

	@media (max-width: 480px) {
		.grid {
			grid-template-columns: repeat(auto-fill, minmax(110px, 1fr));
			gap: 6px;
		}
	}
</style>