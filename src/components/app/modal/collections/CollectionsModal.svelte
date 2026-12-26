<script lang="ts">
	import {untrack} from "svelte";
	import Lightbox from "#components/app/Lightbox.svelte";
	import * as api from "#lib/api/index.ts";
	import {modals} from "#lib/stores/modalStore.ts";
	import {collectionStore, loadCollections} from "#lib/stores/collectionStore.ts";
	import Modal from "#components/ui/Modal.svelte";
	import CollectionFormModal from "#components/app/modal/collections/CollectionFormModal.svelte";
	import CollectionsSidebar from "#components/app/modal/collections/CollectionsSidebar.svelte";
	import CollectionHeader from "#components/app/modal/collections/CollectionHeader.svelte";
	import CollectionGallery from "#components/app/modal/collections/CollectionGallery.svelte";

	type CollectionImage = [string, number, number, number[] | null, null];
	type ConfirmAction =
			| { type: "deleteCollection"; collectionId: number }
			| { type: "clearCollection"; collectionId: number }
			| { type: "removeFromCollection"; imagePath: string }
			| { type: "deleteFromDb"; imagePath: string }
			| { type: "deleteFromSystem"; imagePath: string };

	const CONFIRM_SPECS: Record<ConfirmAction["type"], { title: string; confirmText: string }> = {
		deleteCollection: { title: "Delete this collection?", confirmText: "Delete Collection" },
		clearCollection: { title: "Remove all images?", confirmText: "Remove All" },
		removeFromCollection: { title: "Remove from collection?", confirmText: "Remove" },
		deleteFromDb: { title: "Delete from database?", confirmText: "Delete from index" },
		deleteFromSystem: { title: "Delete from system?", confirmText: "Delete file" },
	};

	let selectedCollectionId = $state<number | null>(null);
	let collectionImages = $state<CollectionImage[]>([]);
	let selectedImagePaths = $state(new Set<string>());
	let contextMenu = $state<{ x: number; y: number; path: string } | null>(null);
	let pendingConfirm = $state<ConfirmAction | null>(null);
	let selectedImage = $state<{ path: string; score: number } | null>(null);

	let collectionIsOpen = $derived($modals.collection);
	let selectedCollection = $derived(
			$collectionStore.collections.find((c) => c.id === selectedCollectionId) ?? null
	);

	function resetModalState() {
		selectedCollectionId = null;
		collectionImages = [];
		selectedImagePaths = new Set();
		contextMenu = null;
		pendingConfirm = null;
		selectedImage = null;
	}

	$effect(() => {
		if (collectionIsOpen) {
			loadCollections();
		} else {
			untrack(resetModalState);
		}
	});

	function dropFromSelection(paths: string[]) {
		const removed = new Set(paths);
		collectionImages = collectionImages.filter(([p]) => !removed.has(p));
		selectedImagePaths = new Set([...selectedImagePaths].filter((p) => !removed.has(p)));
	}

	async function selectCollection(collectionId: number) {
		selectedCollectionId = collectionId;
		selectedImagePaths = new Set();
		contextMenu = null;

		try {
			const items = await api.getCollectionItems(collectionId);
			collectionImages = items.map(
					(item): CollectionImage => [item.path, 0, item.aspect_ratio, item.thumbnail, null]
			);
		} catch (e) {
			console.error("Failed to load collection items:", e);
			collectionImages = [];
		}
	}

	function openConfirm(action: ConfirmAction) {
		contextMenu = null;
		pendingConfirm = action;
		const spec = CONFIRM_SPECS[action.type];

		modals.open("confirmation", {
			title: spec.title,
			confirmText: spec.confirmText,
			body: confirmBody,
			onConfirm: () => executeConfirm(action),
			onCancel: () => (pendingConfirm = null),
		});
	}

	async function executeConfirm(action: ConfirmAction) {
		try {
			if (action.type === "deleteCollection") {
				await api.deleteCollection(action.collectionId);
				await loadCollections();
				selectedCollectionId = null;
				collectionImages = [];
				return;
			}

			if (action.type === "clearCollection") {
				const paths = collectionImages.map(([p]) => p);
				for (const path of paths) {
					await api.removeFromCollection(action.collectionId, path);
				}
				collectionImages = [];
				selectedImagePaths = new Set();
				return;
			}

			const { imagePath } = action;
			if (action.type === "removeFromCollection" && selectedCollectionId) {
				await api.removeFromCollection(selectedCollectionId, imagePath);
			} else if (action.type === "deleteFromDb") {
				await api.deleteFromDb(imagePath);
			} else if (action.type === "deleteFromSystem") {
				await api.deleteFromSystem(imagePath);
			}
			dropFromSelection([imagePath]);
		} catch (e) {
			console.error("Collection action failed:", e);
		} finally {
			pendingConfirm = null;
		}
	}

	function openLightbox(path: string) {
		const match = collectionImages.find(([p]) => p === path);
		if (match) selectedImage = { path: match[0], score: match[1] };
		contextMenu = null;
	}

	function editCollection() {
		if (!selectedCollection) return;
		modals.open("collectionForm", {
			mode: "edit",
			id: selectedCollection.id,
			name: selectedCollection.name,
			description: selectedCollection.description ?? "",
		});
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
			<CollectionsSidebar
					collections={$collectionStore.collections}
					selectedId={selectedCollectionId}
					onSelect={selectCollection}
					onCreate={() => modals.open("collectionForm", { mode: "create" })}
			/>

			<div class="collections-content">
				{#if selectedCollection}
					<CollectionHeader
							collection={selectedCollection}
							onEdit={editCollection}
							onClear={() => openConfirm({ type: "clearCollection", collectionId: selectedCollection.id })}
							onDelete={() => openConfirm({ type: "deleteCollection", collectionId: selectedCollection.id })}
					/>
					<CollectionGallery
							images={collectionImages}
							selectedCount={selectedImagePaths.size}
							{contextMenu}
							onOpen={openLightbox}
							onRemove={(path) => openConfirm({ type: "removeFromCollection", imagePath: path })}
							onDeleteFromDb={(path) => openConfirm({ type: "deleteFromDb", imagePath: path })}
							onDeleteFromSystem={(path) => openConfirm({ type: "deleteFromSystem", imagePath: path })}
					/>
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

<CollectionFormModal />

{#snippet confirmBody()}
	{#if pendingConfirm?.type === "deleteCollection"}
		<p>
			This will permanently delete the collection "<strong>{selectedCollection?.name}</strong>".
			Images will remain on disk and in the database.
		</p>
	{:else if pendingConfirm?.type === "clearCollection"}
		<p>
			This will remove all <strong>{collectionImages.length}</strong>
			image{collectionImages.length !== 1 ? "s" : ""} from this collection.
			Images will not be deleted from the database or system.
		</p>
	{:else if pendingConfirm?.type === "removeFromCollection"}
		<p>
			This will remove this image from the collection. The image will remain in the
			database and on your system.
		</p>
	{:else if pendingConfirm?.type === "deleteFromDb"}
		<p>
			This will remove this image from Scout's index. The image file will remain on your
			system.
		</p>
	{:else if pendingConfirm?.type === "deleteFromSystem"}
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
		box-shadow: var(--shadow-modal);
		overflow: hidden;
	}

	.collections-modal-body {
		display: flex;
		flex: 1;
		overflow: hidden;
		min-height: 0;
	}

	.collections-content {
		flex: 1;
		display: flex;
		flex-direction: column;
		overflow: hidden;
		position: relative;
		min-width: 0;
	}

	.empty-state {
		flex: 1;
		display: flex;
		align-items: center;
		justify-content: center;
		color: var(--primary-very-light);
		font-size: var(--font-small);
	}
</style>