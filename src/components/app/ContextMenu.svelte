<script lang="ts">
	import type {Collection} from "$types/collection";
	import {
		IconArrowBadgeRight,
		IconCheck,
		IconCopy,
		IconFileStack,
		IconFolder,
		IconListSearch,
		IconPhoto,
		IconPlus,
		IconTrash,
		IconTrashX,
		IconX
	} from "@tabler/icons-svelte-runes";

	let {
		x,
		y,
		selectedPaths,
		contextMenuPath,
		collections,
		imageCollectionsMap,
		onOpen,
		onShowInFolder,
		onFindSimilar,
		onCopyPath,
		onAddToCollection,
		onRemoveFromCollection,
		onOpenCollectionsModal,
		onMarkCorrect,
		onMarkIncorrect,
		onDeleteFromDb,
		onDeleteFromSystem,
	}: {
		x: number;
		y: number;
		selectedPaths: Set<string>;
		contextMenuPath: string | null | undefined;
		collections: Collection[];
		imageCollectionsMap: Map<string, Set<number>>;
		onOpen: () => void;
		onShowInFolder: () => void;
		onFindSimilar: () => void;
		onCopyPath: () => void;
		onAddToCollection: (collectionId: number) => void;
		onRemoveFromCollection: (collectionId: number) => void;
		onOpenCollectionsModal: () => void;
		onMarkCorrect: () => void;
		onMarkIncorrect: () => void;
		onDeleteFromDb: () => void;
		onDeleteFromSystem: () => void;
	} = $props();

	let imageCollections = $derived(
		(contextMenuPath && imageCollectionsMap.get(contextMenuPath)) ||
			new Set<number>(),
	);
	let multiSelect = $derived(selectedPaths.size > 1);
	let showCollectionSubmenu = $state(false);

	function toggleCollection(e: MouseEvent, collection: Collection) {
		e.stopPropagation();
		if (imageCollections.has(collection.id)) {
			onRemoveFromCollection(collection.id);
		} else {
			onAddToCollection(collection.id);
		}
	}
</script>

<div
		class="ctx-menu"
		style:left="{x}px"
		style:top="{y}px"
		role="menu"
		tabindex="-1"
		onclick={(e: MouseEvent) => e.stopPropagation()}
		onkeydown={(e: KeyboardEvent) => e.stopPropagation()}
>
	{#if multiSelect}
		<div class="ctx-header">{selectedPaths.size} images selected</div>
	{:else}
		<button class="ctx-item" role="menuitem" onclick={onOpen}>
			<IconPhoto size={18} />
			Open
		</button>
		<button class="ctx-item" role="menuitem" onclick={onShowInFolder}>
			<IconFolder size={18} />
			Show in folder
		</button>
		<button class="ctx-item" role="menuitem" onclick={onFindSimilar}>
			<IconListSearch size={18} />
			Find similar
		</button>
		<button class="ctx-item" role="menuitem" onclick={onCopyPath}>
			<IconCopy size={18} />
			Copy path
		</button>
		<div class="ctx-divider"></div>
	{/if}

	<div
			class="ctx-item ctx-submenu-trigger"
			role="menuitem"
			tabindex="-1"
			onmouseenter={() => (showCollectionSubmenu = true)}
			onmouseleave={() => (showCollectionSubmenu = false)}
			onkeydown={(e: KeyboardEvent) => {
			if (e.key === "Enter" || e.key === " ") {
				showCollectionSubmenu = !showCollectionSubmenu;
			}
		}}
	>
		<IconFileStack size={18} />
		<span>Add to collection</span>
		<span class="ctx-arrow">
			<IconArrowBadgeRight size={22} />
		</span>

		{#if showCollectionSubmenu}
			<div class="ctx-submenu" role="menu" tabindex="-1">
				<div class="submenu-scroll">
					{#if collections.length === 0}
						<div class="ctx-empty">No collections yet</div>
					{:else}
						{#each collections as collection (collection.id)}
							{@const inCollection = imageCollections.has(collection.id)}
							<button
									class="ctx-item ctx-collection-item"
									class:in-collection={inCollection}
									role="menuitem"
									onclick={(e: MouseEvent) => toggleCollection(e, collection)}
							>
								{#if inCollection}
									<IconCheck size={12} />
								{:else}
									<IconPlus size={12} />
								{/if}
								{collection.name}
							</button>
						{/each}
					{/if}
				</div>
				<div class="ctx-divider"></div>
				<button
						class="ctx-item ctx-dim"
						role="menuitem"
						onclick={(e: MouseEvent) => {
						e.stopPropagation();
						onOpenCollectionsModal();
					}}
				>
					Manage collections...
				</button>
			</div>
		{/if}
	</div>

	<div class="ctx-divider"></div>

	<button class="ctx-item ctx-correct" role="menuitem" onclick={onMarkCorrect}>
		<IconCheck size={18} />
		Relevant
	</button>
	<button class="ctx-item ctx-incorrect" role="menuitem" onclick={onMarkIncorrect}>
		<IconX size={18} />
		Not relevant
	</button>

	<div class="ctx-divider"></div>

	<button class="ctx-item ctx-warn" role="menuitem" onclick={onDeleteFromDb}>
		<IconTrashX size={18} />
		Remove from index
	</button>
	<button class="ctx-item ctx-danger" role="menuitem" onclick={onDeleteFromSystem}>
		<IconTrash size={18} />
		Delete from system
	</button>
</div>

<style>
	.ctx-menu {
		position: fixed;
		background: var(--background);
		border: var(--border-small) solid var(--primary-dark);
		border-radius: 8px;
		padding: 6px;
		min-width: 210px;
		box-shadow:
			0 16px 48px rgba(0, 0, 0, 0.6),
			0 0 0 1px rgba(124, 58, 237, 0.1);
		z-index: 150;
		display: flex;
		flex-direction: column;
		gap: 1px;
	}

	.ctx-header {
		padding: 6px 10px 8px;
		font-size: 11px;
		color: var(--primary-very-light);
		text-transform: uppercase;
		letter-spacing: 1px;
		border-bottom: var(--border-small) solid var(--primary-dark);
		margin-bottom: 4px;
	}

	.ctx-item {
		display: flex;
		align-items: center;
		gap: 8px;
		padding: 7px 10px;
		border-radius: 4px;
		background: transparent;
		border: none;
		color: var(--primary-very-light);
		font-family: inherit;
		font-size: 12px;
		cursor: pointer;
		text-align: left;
		transition: all 0.15s;
		width: 100%;
	}

	.ctx-item:hover {
		background: rgba(124, 58, 237, 0.1);
		color: var(--text-colour);
	}

	.ctx-divider {
		height: 1px;
		background: var(--primary-dark);
		margin: 3px 0;
	}

	.ctx-arrow {
		margin-left: auto;
	}

	.ctx-submenu-trigger {
		position: relative;
	}

	.ctx-submenu {
		position: absolute;
		left: 100%;
		top: 0;
		background: var(--background);
		border: var(--border-small) solid var(--primary-dark);
		border-radius: 8px;
		padding: 6px;
		min-width: 180px;
		box-shadow:
			0 16px 48px rgba(0, 0, 0, 0.6),
			0 0 0 1px rgba(124, 58, 237, 0.1);
		z-index: 151;
		display: flex;
		flex-direction: column;
		gap: 1px;
	}

	.submenu-scroll {
		max-height: 200px;
		overflow-y: auto;
		display: flex;
		flex-direction: column;
		gap: 1px;
	}

	.submenu-scroll::-webkit-scrollbar {
		width: 4px;
	}

	.submenu-scroll::-webkit-scrollbar-thumb {
		background: var(--primary-dark);
		border-radius: 2px;
	}

	.ctx-collection-item.in-collection {
		color: var(--primary-light);
	}

	.ctx-empty {
		padding: 8px 10px;
		font-size: 11px;
		color: var(--primary-very-light);
	}

	.ctx-dim {
		opacity: 0.6;
		font-size: 11px;
	}

	.ctx-correct {
		color: #4ade80;
		border: var(--border-small) solid rgba(74, 222, 128, 0.3);
		margin-bottom: 2px;
	}

	.ctx-correct:hover {
		background: rgba(74, 222, 128, 0.1);
		border-color: #4ade80;
	}

	.ctx-incorrect {
		color: #f87171;
		border: var(--border-small) solid rgba(248, 113, 113, 0.3);
	}

	.ctx-incorrect:hover {
		background: rgba(248, 113, 113, 0.1);
		border-color: #f87171;
	}

	.ctx-warn {
		color: var(--primary-warn);
	}

	.ctx-warn:hover {
		background: rgba(251, 146, 60, 0.1);
	}

	.ctx-danger {
		color: var(--primary-danger);
	}

	.ctx-danger:hover {
		background: rgba(239, 68, 68, 0.1);
	}
</style>
