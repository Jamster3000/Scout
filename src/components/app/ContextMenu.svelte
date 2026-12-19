<script lang="ts">
	import {selectionStore} from "$lib/stores/selectionStore";
	import {collectionStore} from "$lib/stores/collectionStore";
	import {modals} from "$modalStore";
	import {findSimilar} from "$lib/search";
	import {
		addToCollection,
		copyPath,
		deleteSelected,
		markFeedback,
		openImage,
		removeFromCollection,
		showInFolder
	} from "$lib/selection";
	import Tooltip from "$components/ui/Tooltip.svelte";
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

	//TODO: marking an image as correct or incorrect doesn't work, or at least doesn't provide feedback
	//TODO: removing from index and from system, presumably doesn't work
	//TODO: adding to a collection adds all images not just the selected one(s)
	//TODO: should have a animation transition to appear and disappear

	let menu = $derived($selectionStore.contextMenu);
	let selectedPaths = $derived($selectionStore.selectedPaths);
	let multiSelect = $derived(selectedPaths.size > 1);
	let showCollectionSubmenu = $state(false);

	let imageCollections = $derived(
			(menu?.path && $collectionStore.imageCollectionsMap.get(menu.path)) ||
			new Set<number>(),
	);
	let collections = $derived($collectionStore.collections);

	function toggleCollection(e: MouseEvent, collectionId: number, inCollection: boolean) {
		e.stopPropagation();
		if (inCollection) {
			removeFromCollection(collectionId);
		} else {
			addToCollection(collectionId);
		}
	}
</script>

{#if menu}
	<div
			class="ctx-menu"
			style:left="{menu.x}px"
			style:top="{menu.y}px"
			role="menu"
			tabindex="-1"
			onclick={(e: MouseEvent) => e.stopPropagation()}
			onkeydown={(e: KeyboardEvent) => e.stopPropagation()}
	>
		{#if multiSelect}
			<div class="ctx-header">{selectedPaths.size} images selected</div>
		{:else}
			<Tooltip text="Open the image in your default viewer" position="right">
				<button class="ctx-item" role="menuitem" onclick={() => openImage(menu.path)}>
					<IconPhoto size={18} /> Open
				</button>
			</Tooltip>
			<Tooltip text="Reveal this file in your OS file manager" position="right">
				<button class="ctx-item" role="menuitem" onclick={() => showInFolder(menu.path)}>
					<IconFolder size={18} /> Show in folder
				</button>
			</Tooltip>
			<Tooltip text="Search for visually similar images in your index" position="right">
				<button class="ctx-item" role="menuitem" onclick={() => findSimilar(menu.path)}>
					<IconListSearch size={18} /> Find similar
				</button>
			</Tooltip>
			<Tooltip text="Copy the full file path to your clipboard" position="right">
				<button class="ctx-item" role="menuitem" onclick={() => copyPath(menu.path)}>
					<IconCopy size={18} /> Copy path
				</button>
			</Tooltip>
			<div class="ctx-divider"></div>
		{/if}

		<Tooltip
				text={multiSelect
				? `Add or remove ${selectedPaths.size} selected images in collections`
				: "Add or remove this image in collections"}
				position="left"
		>
			<div
					class="ctx-item ctx-submenu-trigger"
					role="menuitem"
					tabindex="-1"
					onmouseenter={() => (showCollectionSubmenu = true)}
					onmouseleave={() => (showCollectionSubmenu = false)}
					onkeydown={(e: KeyboardEvent) =>
					(e.key === "Enter" || e.key === " ") &&
					(showCollectionSubmenu = !showCollectionSubmenu)}
			>
				<IconFileStack size={18} />
				<span>Add to collection</span>
				<span class="ctx-arrow"><IconArrowBadgeRight size={22} /></span>

				{#if showCollectionSubmenu}
					<div class="ctx-submenu" role="menu" tabindex="-1">
						<div class="submenu-scroll">
							{#if collections.length === 0}
								<div class="ctx-empty">No collections yet</div>
							{:else}
								{#each collections as collection (collection.id)}
									{@const inCollection = imageCollections.has(collection.id)}
									<Tooltip
											text={inCollection
											? `Remove from "${collection.name}"`
											: `Add to "${collection.name}"`}
											position="right"
									>
										<button
												class="ctx-item ctx-collection-item"
												class:in-collection={inCollection}
												role="menuitem"
												onclick={(e: MouseEvent) => toggleCollection(e, collection.id, inCollection)}
										>
											{#if inCollection}
												<IconCheck size={12} />
											{:else}
												<IconPlus size={12} />
											{/if}
											{collection.name}
										</button>
									</Tooltip>
								{/each}
							{/if}
						</div>
						<div class="ctx-divider"></div>
						<Tooltip text="Open the collections manager modal" position="right">
							<button
									class="ctx-item ctx-dim"
									role="menuitem"
									onclick={(e: MouseEvent) => {
									e.stopPropagation();
									selectionStore.update(s => ({ ...s, contextMenu: null }));
									modals.open("collection");
								}}
							>
								Manage collections...
							</button>
						</Tooltip>
					</div>
				{/if}
			</div>
		</Tooltip>

		<div class="ctx-divider"></div>

		<Tooltip text="Mark as a good match to help improve search results" position="right">
			<button class="ctx-item ctx-correct" role="menuitem" onclick={() => markFeedback(1)}>
				<IconCheck size={18} /> Relevant
			</button>
		</Tooltip>
		<Tooltip text="Mark as a poor match to help improve search results" position="right">
			<button class="ctx-item ctx-incorrect" role="menuitem" onclick={() => markFeedback(-1)}>
				<IconX size={18} /> Not relevant
			</button>
		</Tooltip>

		<div class="ctx-divider"></div>

		<Tooltip
				text={multiSelect
				? `Remove ${selectedPaths.size} images from Scout's index (files stay on disk)`
				: "Remove from Scout's index; the file remains on your system"}
				position="right"
		>
			<button class="ctx-item ctx-warn" role="menuitem" onclick={() => deleteSelected("db")}>
				<IconTrashX size={18} /> Remove from index
			</button>
		</Tooltip>
		<Tooltip
				text={multiSelect
				? `Permanently delete ${selectedPaths.size} files from storage`
				: "Permanently delete this file from storage"}
				position="right"
		>
			<button class="ctx-item ctx-danger" role="menuitem" onclick={() => deleteSelected("system")}>
				<IconTrash size={18} /> Delete from system
			</button>
		</Tooltip>
	</div>
{/if}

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
		font-size: var(--font-medium);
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
		font-size: var(--font-medium);
		cursor: pointer;
		text-align: left;
		transition: all 0.15s;
		width: 100%;
	}
	.ctx-item:hover {
		background: var(--primary-tint-medium);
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