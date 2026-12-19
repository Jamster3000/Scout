<script lang="ts">
	import Gallery from "$components/app/Gallery.svelte";
	import Lightbox from "$components/app/Lightbox.svelte";
	import * as api from "$lib/api";
	import {modals} from "$modalStore";
	import {collectionStore, loadCollections} from "$lib/stores/collectionStore";
	import {
		IconEdit,
		IconMinus,
		IconPhoto,
		IconPhotoX,
		IconPlus,
		IconTrash,
		IconTrashX
	} from "@tabler/icons-svelte-runes";
	import Button from "$components/ui/Button.svelte";
	import Modal from "$components/ui/Modal.svelte";
	import Tooltip from "$components/ui/Tooltip.svelte";
	import EditCollectionModal from "./EditCollectionModal.svelte";
	import CreateCollectionModal from "./CreateCollectionModal.svelte";

	type CollectionImage = [string, number, number, number[] | null, null];
	type SelectedImage = { path: string; score: number };

	type ConfirmAction =
			| { type: "deleteCollection"; collectionId: number }
			| { type: "clearCollection"; collectionId: number }
			| { type: "removeFromCollection"; imagePath: string }
			| { type: "deleteFromDb"; imagePath: string }
			| { type: "deleteFromSystem"; imagePath: string };

	let selectedCollectionId: number | null = $state(null);
	let selectedCollection = $derived(
			$collectionStore.collections.find((c) => c.id === selectedCollectionId) ?? null
	);
	let collectionImages: CollectionImage[] = $state([]);
	let selectedImagePaths: Set<string> = $state(new Set());
	let contextMenu: { x: number; y: number; path: string } | null = $state(null);
	let deletingPaths: Set<string> = $state(new Set());
	let confirmAction: ConfirmAction | null = $state(null);
	let selectedImage: SelectedImage | null = $state(null);
	let editing: { id: number; name: string; description: string } | null = $state(null);
	let createModalOpen = $state(false);

	let collectionIsOpen = $derived($modals.collection);

	$effect(() => {
		if (!collectionIsOpen) return;
		loadCollections();
	});

	let confirmShown: ConfirmAction | null = $state(null);

	function confirmSpec(action: ConfirmAction): { title: string; confirmText: string } {
		switch (action.type) {
			case "deleteCollection":
				return { title: "Delete this collection?", confirmText: "Delete Collection" };
			case "clearCollection":
				return { title: "Remove all images?", confirmText: "Remove All" };
			case "removeFromCollection":
				return { title: "Remove from collection?", confirmText: "Remove" };
			case "deleteFromDb":
				return { title: "Delete from database?", confirmText: "Delete from index" };
			case "deleteFromSystem":
				return { title: "Delete from system?", confirmText: "Delete file" };
		}
	}

	function openConfirm(action: ConfirmAction) {
		confirmAction = action;
		confirmShown = action;
		const spec = confirmSpec(action);
		modals.open("confirmation", {
			title: spec.title,
			confirmText: spec.confirmText,
			body: confirmBody,
			onConfirm: runConfirm,
			onCancel: () => {
				confirmAction = null;
				confirmShown = null;
			},
		});
	}

	async function runConfirm() {
		switch (confirmAction?.type) {
			case "deleteCollection":
				return executeDeleteCollection();
			case "clearCollection":
				return executeClearCollection();
			case "removeFromCollection":
				return executeRemoveFromCollection();
			case "deleteFromDb":
				return executeDeleteImageFromDb();
			case "deleteFromSystem":
				return executeDeleteImageFromSystem();
		}
	}

	function dropFromSelection(imagePath: string) {
		selectedImagePaths = new Set(
				[...selectedImagePaths].filter((p) => p !== imagePath)
		);
	}

	async function selectCollection(collectionId: number) {
		selectedCollectionId = collectionId;
		selectedImagePaths = new Set();
		contextMenu = null;

		try {
			const items = await api.getCollectionItems(collectionId);
			collectionImages = items.map(
					(item): CollectionImage => [
						item.path,
						0,
						item.aspect_ratio,
						item.thumbnail,
						null,
					]
			);
		} catch (e) {
			console.error("Failed to load collection items:", e);
			collectionImages = [];
		}
	}

	function deleteCollection() {
		if (!selectedCollectionId) return;
		openConfirm({ type: "deleteCollection", collectionId: selectedCollectionId });
	}

	async function executeDeleteCollection() {
		if (confirmAction?.type !== "deleteCollection") return;
		const collectionId = confirmAction.collectionId;
		try {
			await api.deleteCollection(collectionId);
			await loadCollections();
			selectedCollectionId = null;
			collectionImages = [];
		} catch (e) {
			console.error("Failed to delete collection:", e);
		}
		confirmAction = null;
	}

	function openLightbox(path: string) {
		const imageData = collectionImages.find(([p]) => p === path);
		if (imageData) {
			selectedImage = { path: imageData[0], score: imageData[1] };
		}
		contextMenu = null;
	}

	function removeFromCollection(imagePath: string) {
		if (!selectedCollectionId) return;
		openConfirm({ type: "removeFromCollection", imagePath });
		contextMenu = null;
	}

	async function executeRemoveFromCollection() {
		if (confirmAction?.type !== "removeFromCollection") return;
		if (!selectedCollectionId) return;

		const imagePath = confirmAction.imagePath;
		confirmAction = null;
		try {
			deletingPaths = new Set([imagePath]);
			await new Promise((r) => setTimeout(r, 500));

			await api.removeFromCollection(selectedCollectionId, imagePath);
			collectionImages = collectionImages.filter(([p]) => p !== imagePath);
			dropFromSelection(imagePath);
		} catch (e) {
			console.error("Failed to remove from collection:", e);
		}
		deletingPaths = new Set();
	}

	function deleteImageFromDb(imagePath: string) {
		if (!selectedCollectionId) return;
		openConfirm({ type: "deleteFromDb", imagePath });
		contextMenu = null;
	}

	async function executeDeleteImageFromDb() {
		if (confirmAction?.type !== "deleteFromDb") return;
		const imagePath = confirmAction.imagePath;
		confirmAction = null;
		try {
			deletingPaths = new Set([imagePath]);
			await new Promise((r) => setTimeout(r, 500));

			await api.deleteFromDb(imagePath);
			collectionImages = collectionImages.filter(([p]) => p !== imagePath);
			dropFromSelection(imagePath);
		} catch (e) {
			console.error("Failed to delete from database:", e);
		}
		deletingPaths = new Set();
	}

	function deleteImageFromSystem(imagePath: string) {
		if (!selectedCollectionId) return;
		openConfirm({ type: "deleteFromSystem", imagePath });
		contextMenu = null;
	}

	async function executeDeleteImageFromSystem() {
		if (confirmAction?.type !== "deleteFromSystem") return;
		const imagePath = confirmAction.imagePath;
		confirmAction = null;
		try {
			deletingPaths = new Set([imagePath]);
			await new Promise((r) => setTimeout(r, 500));

			await api.deleteFromSystem(imagePath);
			collectionImages = collectionImages.filter(([p]) => p !== imagePath);
			dropFromSelection(imagePath);
		} catch (e) {
			console.error("Failed to delete from system:", e);
		}
		deletingPaths = new Set();
	}

	function clearCollectionImages() {
		if (!selectedCollectionId) return;
		openConfirm({ type: "clearCollection", collectionId: selectedCollectionId });
	}

	async function executeClearCollection() {
		if (confirmAction?.type !== "clearCollection") return;
		const collectionId = confirmAction.collectionId;
		confirmAction = null;
		try {
			deletingPaths = new Set(collectionImages.map(([p]) => p));
			await new Promise((r) => setTimeout(r, 500));

			for (const [path] of collectionImages) {
				await api.removeFromCollection(collectionId, path);
			}
			collectionImages = [];
			selectedImagePaths = new Set();
		} catch (e) {
			console.error("Failed to clear collection:", e);
		}
		deletingPaths = new Set();
	}

	function editCollection() {
		if (!selectedCollection) return;
		editing = {
			id: selectedCollection.id,
			name: selectedCollection.name,
			description: selectedCollection.description ?? "",
		};
	}

	async function saveEditCollection(name: string, description: string) {
		if (!editing) return;
		const id = editing.id;
		try {
			await api.renameCollection(id, name);
			await loadCollections();
			editing = null;
		} catch (e) {
			console.error("Failed to edit collection:", e);
		}
	}
</script>

<Modal
		isOpen={collectionIsOpen}
		width="min(1400px, 95vw)"
		padding="none"
		onClose={() => modals.close("collection")}
>
	<div class="collections-modal-content">
		<div class="collections-modal-body">
			<div class="collections-sidebar">
				<div class="sidebar-header">
					<h3>Collections</h3>
					<Tooltip text="Create a new collection" position="left">
						<Button
								variant="transparent"
								iconOnly={true}
								onclick={() => (createModalOpen = true)}
								ariaLabel="New collection"
						>
							<IconPlus size={18} />
						</Button>
					</Tooltip>
				</div>

				<div class="collections-list">
					{#each $collectionStore.collections as collection (collection.id)}
						<div
								class="collection-item-wrapper"
								class:active={selectedCollectionId === collection.id}
						>
							<Tooltip text={collection.description || `Open "${collection.name}"`} position="right">
								<Button
										variant="transparent"
										type="button"
										onclick={() => selectCollection(collection.id)}
								>
									{collection.name}
								</Button>
							</Tooltip>
						</div>
					{/each}
				</div>
			</div>

			<div class="collections-content">
				{#if selectedCollection}
					<div class="content-header">
						<div class="header-title">
							<h3>{selectedCollection.name}</h3>
							{#if selectedCollection.description}
								<p class="header-description">{selectedCollection.description}</p>
							{/if}
						</div>
						<div class="header-buttons">
							<Tooltip text="Edit collection name and description" position="bottom">
								<Button
										variant="transparent"
										iconOnly={true}
										onclick={editCollection}
										ariaLabel="Edit collection name and description"
								>
									<IconEdit size={25} />
								</Button>
							</Tooltip>
							<Tooltip text="Remove all images from collection" position="bottom">
								<Button
										variant="transparent"
										iconOnly={true}
										onclick={clearCollectionImages}
										ariaLabel="Remove all images from collection"
								>
									<IconPhotoX size={25} />
								</Button>
							</Tooltip>
							<Tooltip text="Delete collection" position="bottom">
								<Button
										variant="transparent"
										iconOnly={true}
										onclick={deleteCollection}
										ariaLabel="Delete collection"
								>
									<IconTrash size={25} />
								</Button>
							</Tooltip>
						</div>
					</div>

					<div class="gallery-wrapper">
						{#if collectionImages.length > 0}
							<Gallery
									items={collectionImages}
									subtitle="No images in this collection. Search for some images first."
									showTotalSearchCount={false}
							/>
						{:else}
							<div class="empty-state">
								<p>No images in this collection</p>
							</div>
						{/if}
					</div>

					{#if contextMenu}
						{@const menu = contextMenu}
						<div
								class="collection-context-menu"
								style:left="{menu.x}px"
								style:top="{menu.y}px"
								role="menu"
						>
							{#if selectedImagePaths.size > 1}
								<div class="ctx-header">{selectedImagePaths.size} images selected</div>
							{/if}
							<Tooltip text="View image in lightbox" position="right">
								<button type="button" class="menu-item" onclick={() => openLightbox(menu.path)}>
									<IconPhoto size={22} /> Open
								</button>
							</Tooltip>
							<Tooltip text="Remove from this collection (stays in index and on disk)" position="right">
								<button type="button" class="menu-item" onclick={() => removeFromCollection(menu.path)}>
									<IconMinus size={22} /> Remove from collection
								</button>
							</Tooltip>
							<Tooltip text="Remove from Scout's index (file stays on disk)" position="right">
								<button type="button" class="menu-item menu-warn" onclick={() => deleteImageFromDb(menu.path)}>
									<IconTrashX size={22} /> Delete from database
								</button>
							</Tooltip>
							<Tooltip text="Permanently delete this file from storage" position="right">
								<button type="button" class="menu-item menu-danger" onclick={() => deleteImageFromSystem(menu.path)}>
									<IconTrash size={22} /> Delete from system
								</button>
							</Tooltip>
						</div>
					{/if}
				{:else}
					<div class="empty-state">
						<p>Select a collection to view images</p>
					</div>
				{/if}
			</div>
		</div>
	</div>
</Modal>

{#if selectedImage}
	<Lightbox
			imagePath={selectedImage.path}
			score={selectedImage.score}
			onClose={() => (selectedImage = null)}
	/>
{/if}

<CreateCollectionModal
		isOpen={createModalOpen}
		onClose={() => (createModalOpen = false)}
/>

<EditCollectionModal
		isOpen={!!editing}
		initialName={editing?.name ?? ""}
		initialDescription={editing?.description ?? ""}
		onSave={saveEditCollection}
		onClose={() => (editing = null)}
/>

{#snippet confirmBody()}
	{#if confirmShown?.type === "deleteCollection"}
		<p>
			This will permanently delete the collection "<strong>{selectedCollection?.name}</strong>".
			Images will remain on disk and in the database.
		</p>
	{:else if confirmShown?.type === "clearCollection"}
		<p>
			This will remove all <strong>{collectionImages.length}</strong>
			image{collectionImages.length !== 1 ? "s" : ""} from this collection.
			Images will not be deleted from the database or system.
		</p>
	{:else if confirmShown?.type === "removeFromCollection"}
		<p>
			This will remove this image from the collection. The image will remain in the
			database and on your system.
		</p>
	{:else if confirmShown?.type === "deleteFromDb"}
		<p>
			This will remove this image from Scout's index. The image file will remain on your
			system.
		</p>
	{:else if confirmShown?.type === "deleteFromSystem"}
		<p>
			<strong>This will permanently delete the image file from your computer.</strong>
			This action cannot be undone.
		</p>
	{/if}
{/snippet}

<style>
	.collections-modal-content {
		background: var(--background);
		border: var(--border-small) solid var(--primary-dark);
		border-radius: 12px;
		width: 100%;
		height: 80vh;
		max-height: 85vh;
		display: flex;
		flex-direction: column;
		box-shadow: 0 16px 48px rgba(0, 0, 0, 0.6);
		overflow: hidden;
	}

	.collections-modal-body {
		display: flex;
		flex: 1;
		overflow: hidden;
		min-height: 0;
	}

	.collections-sidebar {
		width: 280px;
		border-right: var(--border-small) solid var(--primary-dark);
		display: flex;
		flex-direction: column;
		background: var(--background);
		flex-shrink: 0;
		overflow: hidden;
	}

	.sidebar-header {
		display: flex;
		justify-content: space-between;
		align-items: center;
		padding: 16px 20px;
		border-bottom: var(--border-small) solid var(--primary-dark);
		flex-shrink: 0;
		height: 75px;
		box-sizing: border-box;
	}

	.sidebar-header h3 {
		margin: 0;
		color: var(--primary-very-light);
		font-size: 14px;
		font-weight: 600;
		text-transform: uppercase;
		letter-spacing: 1px;
	}

	.collections-list {
		flex: 1;
		overflow-y: auto;
		display: flex;
		flex-direction: column;
		gap: 6px;
		padding: 12px 8px;
	}

	.collection-item-wrapper {
		width: 100%;
		display: flex;
		justify-content: center;
	}

	.collection-item-wrapper :global(.btn) {
		width: 92%;
		justify-content: flex-start;
	}

	.collection-item-wrapper.active :global(.btn) {
		border-color: var(--primary);
		background: rgba(124, 58, 237, 0.15);
	}

	.collections-content {
		flex: 1;
		display: flex;
		flex-direction: column;
		overflow: hidden;
		position: relative;
		min-width: 0;
	}

	.content-header {
		display: flex;
		justify-content: space-between;
		align-items: center;
		padding: 16px 50px;
		border-bottom: var(--border-small) solid var(--primary-dark);
		flex-shrink: 0;
		gap: 12px;
		height: 75px;
		box-sizing: border-box;
	}

	.header-title {
		flex: 1;
		min-width: 0;
	}

	.content-header h3 {
		margin: 0 0 4px 0;
		color: var(--primary-very-light);
		font-size: 16px;
		font-weight: 600;
	}

	.header-description {
		margin: 0;
		font-size: 12px;
		color: var(--primary-very-light);
		line-height: 1.3;
	}

	.header-buttons {
		display: flex;
		align-items: center;
		gap: 6px;
		flex-shrink: 0;
	}

	.gallery-wrapper {
		flex: 1;
		display: flex;
		flex-direction: column;
		overflow: hidden;
		min-height: 0;
		padding-top: 15px;
	}

	.empty-state {
		flex: 1;
		display: flex;
		align-items: center;
		justify-content: center;
		color: var(--primary-very-light);
		font-size: 14px;
	}

	.collection-context-menu {
		position: fixed;
		background: var(--background);
		border: var(--border-small) solid var(--primary-dark);
		border-radius: 8px;
		padding: 6px;
		min-width: 200px;
		box-shadow:
				0 16px 48px rgba(0, 0, 0, 0.6),
				0 0 0 1px rgba(124, 58, 237, 0.1);
		z-index: 100;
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

	.menu-item {
		display: flex;
		align-items: center;
		gap: 8px;
		padding: 8px 10px;
		border-radius: 4px;
		background: transparent;
		border: none;
		color: var(--primary-very-light);
		font-family: inherit;
		font-size: 12px;
		cursor: pointer;
		text-align: left;
		transition: all 0.15s;
	}

	.menu-item:hover {
		background: rgba(124, 58, 237, 0.1);
		color: var(--text-color);
	}

	.menu-warn {
		color: var(--primary-warn);
	}

	.menu-warn:hover {
		background: rgba(251, 146, 60, 0.1);
	}

	.menu-danger {
		color: var(--primary-danger);
	}

	.menu-danger:hover {
		background: rgba(239, 68, 68, 0.1);
	}

	.collections-list::-webkit-scrollbar {
		width: 6px;
	}

	.collections-list::-webkit-scrollbar-track {
		background: transparent;
	}

	.collections-list::-webkit-scrollbar-thumb {
		background: rgba(124, 58, 237, 0.3);
		border-radius: 3px;
	}

	.collections-list::-webkit-scrollbar-thumb:hover {
		background: rgba(124, 58, 237, 0.5);
	}
</style>