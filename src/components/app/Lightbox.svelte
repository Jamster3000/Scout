<script lang="ts">
	import { convertFileSrc } from "@tauri-apps/api/core";

	let {
		imagePath,
		score,
		rawPreview = null,
		onClose,
		onAddToCollection,
	}: {
		imagePath: string;
		score: number;
		rawPreview?: number[] | null;
		onClose: () => void;
		onAddToCollection?: () => void;
	} = $props();

	let zoomLevel = $state(1);
	let zoomX = $state(50);
	let zoomY = $state(50);
	let blobUrl: string | null = $state(null);

	const fileName = $derived(imagePath.split("\\").pop());
	const displaySrc = $derived(blobUrl ?? convertFileSrc(imagePath));

	$effect(() => {
		if (!rawPreview || rawPreview.length === 0) {
			blobUrl = null;
			return;
		}
		const url = URL.createObjectURL(
			new Blob([new Uint8Array(rawPreview)], { type: "image/jpeg" }),
		);
		blobUrl = url;
		return () => URL.revokeObjectURL(url);
	});

	function handleWheel(e: WheelEvent) {
		e.preventDefault();
		const delta = e.deltaY > 0 ? -0.2 : 0.2;
		zoomLevel = Math.max(1, Math.min(5, zoomLevel + delta));
	}

	function handleMouseMove(e: MouseEvent & { currentTarget: HTMLElement }) {
		if (zoomLevel <= 1) return;
		const rect = e.currentTarget.getBoundingClientRect();
		zoomX = ((e.clientX - rect.left) / rect.width) * 100;
		zoomY = ((e.clientY - rect.top) / rect.height) * 100;
	}

	function resetZoom() {
		if (zoomLevel > 1) {
			zoomLevel = 1;
			zoomX = 50;
			zoomY = 50;
		}
	}
</script>

<svelte:window
	onkeydown={(e: KeyboardEvent) => {
		if (e.key === "Escape") onClose();
	}}
/>

<div
	class="modal-backdrop"
	style="position: fixed; inset: 0; display: grid; place-items: center;"
>
	<div
		class="lightbox-inner"
		role="dialog"
		aria-modal="true"
		aria-label="Image preview"
		style="position: relative; z-index: 1;"
	>
		<button
			type="button"
			class="lightbox-img-wrap"
			onwheel={handleWheel}
			onmousemove={handleMouseMove}
			onclick={resetZoom}
			style="cursor: {zoomLevel > 1
				? 'zoom-out'
				: 'zoom-in'}; background: transparent; border: none; padding: 0;"
			aria-label="Zoomable image, click to reset zoom"
		>
			<img
				src={displaySrc}
				alt={fileName}
				style="transform: scale({zoomLevel}); transform-origin: {zoomX}% {zoomY}%; display: block;"
			/>
		</button>
		<div class="lightbox-meta">
			<span class="lightbox-name">{fileName}</span>
			<span class="lightbox-path">{imagePath}</span>
			<span class="lightbox-score">Match: {(score * 100).toFixed(1)}%</span>
			<span class="lightbox-zoom">{Math.round(zoomLevel * 100)}%</span>
			{#if onAddToCollection}
				<button
					class="btn btn-secondary"
					onclick={onAddToCollection}
					title="Add to collection"
				>
					<svg
						width="14"
						height="14"
						viewBox="0 0 24 24"
						fill="none"
						stroke="currentColor"
						stroke-width="2"
						><path
							d="M19 3H5c-1.1 0-2 .9-2 2v14c0 1.1.9 2 2 2h14c1.1 0 2-.9 2-2V5c0-1.1-.9-2-2-2z"
						/><path d="M7 10h10M7 14h10M7 7h10" /></svg
					>
				</button>
			{/if}
		</div>
		<button class="lightbox-close" onclick={onClose}>✕</button>
	</div>
</div>

<style>
	.lightbox-inner {
		position: relative;
		width: fit-content;
		max-width: 90vw;
		max-height: 90vh;
		display: flex;
		flex-direction: column;
		gap: 12px;
	}

	.lightbox-img-wrap {
		overflow: hidden;
		border-radius: 8px;
		border: var(--border-medium) solid var(--primary-dark);
		max-height: 75vh;
		display: flex;
		align-items: center;
		justify-content: center;
		background: var(--header-background);
		padding: 0;
		width: 100%;
	}

	.lightbox-img-wrap img {
		max-width: 85vw;
		max-height: 75vh;
		object-fit: contain;
		display: block;
		transition: transform 0.1s ease;
		pointer-events: none;
		user-select: none;
	}

	.lightbox-meta {
		display: flex;
		gap: 16px;
		align-items: center;
		padding: 0 4px;
		width: 0;
		min-width: 100%;
		flex-wrap: wrap;
	}

	.lightbox-name {
		font-size: 13px;
		color: var(--primary-very-light);
		font-weight: 500;
	}

	.lightbox-path {
		font-size: var(--font-very-small);
		color: var(--primary-very-light);
		flex: 1;
		overflow: hidden;
		text-overflow: ellipsis;
		white-space: nowrap;
		min-width: 0;
	}

	.lightbox-score {
		font-family: var(--secondary-font);
		font-size: 14px;
		font-weight: 600;
		color: var(--primary-light);
	}

	.lightbox-zoom {
		font-family: var(--secondary-font);
		font-size: var(--font-small);
		color: var(--primary-light);
		min-width: 36px;
		text-align: right;
	}

	.lightbox-close {
		position: absolute;
		top: -12px;
		right: -12px;
		width: 26px;
		height: 26px;
		border-radius: 50%;
		background: var(--header-background);
		border: var(--border-medium) solid var(--primary-dark);
		color: var(--primary-very-light);
		cursor: pointer;
		font-size: var(--font-very-small);
		display: flex;
		align-items: center;
		justify-content: center;
		transition: all 0.2s;
	}

	.lightbox-close:hover {
		border-color: var(--primary);
		color: var(--primary-light);
	}

	@media (max-width: 480px) {
		.lightbox-inner {
			max-width: 95vw;
		}

		.lightbox-meta {
			gap: 8px;
		}

		.lightbox-path {
			display: none;
		}
	}
</style>
