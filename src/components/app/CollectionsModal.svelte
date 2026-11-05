<script lang="ts">
	import Gallery from "./Gallery.svelte";
	import Lightbox from "./Lightbox.svelte";
	import type {Collection} from "$types/collection";
	import * as api from "$lib/api/index";
	import {modals} from "$modalStore";
	import {
		IconEdit,
		IconMinus,
		IconPhoto,
		IconPhotoX,
		IconPlus,
		IconTrash,
		IconTrashX
	} from "@tabler/icons-svelte-runes";
	import Button from "$components/ui/Button.svelte"
	import Modal from "$components/ui/Modal.svelte"

	let {
		collections = $bindable([]),
	}: {
		collections: Collection[];
	} = $props();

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
			collections.find((c) => c.id === selectedCollectionId) ?? null,
	);
	let collectionImages: CollectionImage[] = $state([]);
	let selectedImagePaths: Set<string> = $state(new Set());
	let contextMenu: { x: number; y: number; path: string } | null =
			$state(null);
	let newForm = $state({ open: false, name: "", description: "" });
	let loading = $state(false);
	let deletingPaths: Set<string> = $state(new Set());
	let error: string | null = $state(null);
	let confirmAction: ConfirmAction | null = $state(null);
	let selectedImage: SelectedImage | null = $state(null);
	let editing: { id: number; name: string; description: string } | null =
			$state(null);

	let collectionIsOpen = $derived($modals.collection);

	$effect(() => {
		if (!collectionIsOpen) return;
		api
				.getCollections()
				.then((list) => (collections = list))
				.catch((e) => console.error("Failed to load collections:", e));
	});

	function showError(message: string, duration: number) {
		error = message;
		setTimeout(() => (error = null), duration);
	}

	function dropFromSelection(imagePath: string) {
		selectedImagePaths = new Set(
				[...selectedImagePaths].filter((p) => p !== imagePath),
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
					],
			);
		} catch (e) {
			console.error("Failed to load collection items:", e);
			collectionImages = [];
		}
	}

	async function createCollection() {
		const name = newForm.name.trim();
		if (!name) return;

		if (
				collections.some((c) => c.name.toLowerCase() === name.toLowerCase())
		) {
			showError("A collection with this name already exists", 3000);
			return;
		}

		loading = true;
		const description = newForm.description.trim() || null;
		try {
			const id = await api.createCollection(name, description);
			collections = [
				...collections,
				{
					id,
					name,
					description,
					created_at: Date.now(),
					updated_at: Date.now(),
				},
			];
			newForm = { open: false, name: "", description: "" };
			error = null;
		} catch (e) {
			console.error("Failed to create collection:", e);
			const message = String(e);

			if (message.includes("UNIQUE constraint")) {
				showError("A collection with this name already exists", 4000);
			} else if (message.includes("database is locked")) {
				showError("Database is busy, please try again", 4000);
			} else {
				showError(`Error: ${e}`, 4000);
			}
		} finally {
			loading = false;
		}
	}

	function deleteCollection() {
		if (!selectedCollectionId) return;
		confirmAction = {
			type: "deleteCollection",
			collectionId: selectedCollectionId,
		};
	}

	async function executeDeleteCollection() {
		if (confirmAction?.type !== "deleteCollection") return;
		const collectionId = confirmAction.collectionId;
		try {
			await api.deleteCollection(collectionId);
			collections = collections.filter((c) => c.id !== collectionId);
			selectedCollectionId = null;
			collectionImages = [];
		} catch (e) {
			console.error("Failed to delete collection:", e);
		}
		confirmAction = null;
	}

	function cancelConfirm() {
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
		confirmAction = { type: "removeFromCollection", imagePath };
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
			collectionImages = collectionImages.filter(
					([p]) => p !== imagePath,
			);
			dropFromSelection(imagePath);
		} catch (e) {
			console.error("Failed to remove from collection:", e);
		}
		deletingPaths = new Set();
	}

	function deleteImageFromDb(imagePath: string) {
		if (!selectedCollectionId) return;
		confirmAction = { type: "deleteFromDb", imagePath };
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
			collectionImages = collectionImages.filter(
					([p]) => p !== imagePath,
			);
			dropFromSelection(imagePath);
		} catch (e) {
			console.error("Failed to delete from database:", e);
		}
		deletingPaths = new Set();
	}

	function deleteImageFromSystem(imagePath: string) {
		if (!selectedCollectionId) return;
		confirmAction = { type: "deleteFromSystem", imagePath };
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
			collectionImages = collectionImages.filter(
					([p]) => p !== imagePath,
			);
			dropFromSelection(imagePath);
		} catch (e) {
			console.error("Failed to delete from system:", e);
		}
		deletingPaths = new Set();
	}

	function clearCollectionImages() {
		if (!selectedCollectionId) return;
		confirmAction = {
			type: "clearCollection",
			collectionId: selectedCollectionId,
		};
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

	async function saveEditCollection() {
		if (!editing) return;
		const { id, name, description } = editing;
		try {
			await api.renameCollection(id, name);
			collections = collections.map((c) =>
					c.id === id
							? { ...c, name, description: description.trim() || null }
							: c,
			);
			editing = null;
		} catch (e) {
			console.error("Failed to edit collection:", e);
		}
	}

	function cancelEditCollection() {
		editing = null;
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
					<Button
							variant="transparent"
							iconOnly={true}
							onclick={() => (newForm.open = !newForm.open)}
							title="New collection"
					>
						<IconPlus size={18} />
					</Button>
				</div>

				{#if newForm.open}
					<div class="new-form">
						{#if error}
							<div class="error-message" role="alert">{error}</div>
						{/if}
						<input
								type="text"
								placeholder="Collection name"
								bind:value={newForm.name}
								onkeydown={(e: KeyboardEvent) => e.key === "Enter" && createCollection()}
						/>
						<textarea
								placeholder="Description (optional)"
								bind:value={newForm.description}
								rows="2"
						></textarea>
						<Button
								variant="secondary"
								fontSize="small"
								onclick={createCollection}
								disabled={loading || !newForm.name.trim()}
						>
							Create
						</Button>
					</div>
				{/if}

				<div class="collections-list">
					{#each collections as collection (collection.id)}
						<div
								class="collection-item-wrapper"
								class:active={selectedCollectionId === collection.id}
						>
							<Button
									variant="transparent"
									type="button"
									onclick={() => selectCollection(collection.id)}
							>
								{collection.name}
							</Button>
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
							<Button
									variant="transparent"
									iconOnly={true}
									onclick={editCollection}
									title="Edit collection name and description"
							>
								<IconEdit size={25} />
							</Button>
							<Button
									variant="transparent"
									iconOnly={true}
									onclick={clearCollectionImages}
									title="Remove all images from collection"
							>
								<IconPhotoX size={25} />
							</Button>
							<Button
									variant="transparent"
									iconOnly={true}
									onclick={deleteCollection}
									title="Delete collection"
							>
								<IconTrash size={25} />
							</Button>
						</div>
					</div>

					<div class="gallery-wrapper">
						{#if collectionImages.length > 0}
							<Gallery
									results={collectionImages}
									count={collectionImages.length}
									selectedPaths={selectedImagePaths}
									feedbackFlash={new Map()}
									{deletingPaths}
									layout="grid"
									onCardClick={(e, path) => {
									if (e.ctrlKey || e.metaKey) {
										const next = new Set(selectedImagePaths);
										if (next.has(path)) next.delete(path);
										else next.add(path);
										selectedImagePaths = next;
									} else {
										selectedImagePaths = new Set([path]);
										openLightbox(path);
									}
								}}
									onCardRightClick={(e, path) => {
									e.preventDefault();
									if (!selectedImagePaths.has(path)) {
										selectedImagePaths = new Set([path]);
									}
									const menuW = 200;
									const menuH = selectedImagePaths.size > 1 ? 140 : 160;
									contextMenu = {
										x: e.clientX + menuW > window.innerWidth
											? e.clientX - menuW
											: e.clientX,
										y: e.clientY + menuH > window.innerHeight
											? e.clientY - menuH
											: e.clientY,
										path,
									};
								}}
									onGridClick={() => {
									selectedImagePaths = new Set();
									contextMenu = null;
								}}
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
							<button type="button" class="menu-item" onclick={() => openLightbox(menu.path)}>
								<IconPhoto size={22} /> Open
							</button>
							<button type="button" class="menu-item" onclick={() => removeFromCollection(menu.path)}>
								<IconMinus size={22} /> Remove from collection
							</button>
							<button type="button" class="menu-item menu-warn" onclick={() => deleteImageFromDb(menu.path)}>
								<IconTrashX size={22} /> Delete from database
							</button>
							<button type="button" class="menu-item menu-danger" onclick={() => deleteImageFromSystem(menu.path)}>
								<IconTrash size={22} /> Delete from system
							</button>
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

<Modal
		isOpen={!!editing}
		width="480px"
		title="Edit Collection"
		onClose={cancelEditCollection}
>
	{#if editing}
		<div class="edit-body">
			<div class="edit-field">
				<label for="edit-name-input">Name</label>
				<input
						id="edit-name-input"
						type="text"
						bind:value={editing.name}
						placeholder="Collection name"
				/>
			</div>
			<div class="edit-field">
				<label for="edit-desc-input">Description</label>
				<textarea
						id="edit-desc-input"
						bind:value={editing.description}
						placeholder="Description (optional)"
						rows="3"
				></textarea>
			</div>
		</div>
	{/if}
	{#snippet footer()}
		<Button variant="primary" onclick={cancelEditCollection}>Cancel</Button>
		<Button variant="secondary" onclick={saveEditCollection}>Save</Button>
	{/snippet}
</Modal>

<Modal
		isOpen={confirmAction?.type === "deleteCollection"}
		width="420px"
		title="Delete this collection?"
		onClose={cancelConfirm}
>
	<p class="confirm-desc">
		This will permanently delete the collection "<strong>{selectedCollection?.name}</strong>".
		Images will remain on disk and in the database.
	</p>
	{#snippet footer()}
		<Button variant="primary" onclick={cancelConfirm}>Cancel</Button>
		<Button variant="secondary" onclick={executeDeleteCollection}>Delete Collection</Button>
	{/snippet}
</Modal>

<Modal
		isOpen={confirmAction?.type === "clearCollection"}
		width="420px"
		title="Remove all images?"
		onClose={cancelConfirm}
>
	<p class="confirm-desc">
		This will remove all <strong>{collectionImages.length}</strong>
		image{collectionImages.length !== 1 ? "s" : ""} from this collection.
		Images will not be deleted from the database or system.
	</p>
	{#snippet footer()}
		<Button variant="primary" onclick={cancelConfirm}>Cancel</Button>
		<Button variant="secondary" onclick={executeClearCollection}>Remove All</Button>
	{/snippet}
</Modal>

<Modal
		isOpen={confirmAction?.type === "removeFromCollection"}
		width="420px"
		title="Remove from collection?"
		onClose={cancelConfirm}
>
	<p class="confirm-desc">
		This will remove this image from the collection. The image will remain in the
		database and on your system.
	</p>
	{#snippet footer()}
		<Button variant="primary" onclick={cancelConfirm}>Cancel</Button>
		<Button variant="secondary" onclick={executeRemoveFromCollection}>Remove</Button>
	{/snippet}
</Modal>

<Modal
		isOpen={confirmAction?.type === "deleteFromDb"}
		width="420px"
		title="Delete from database?"
		onClose={cancelConfirm}
>
	<p class="confirm-desc">
		This will remove this image from Scout's index. The image file will remain on your
		system.
	</p>
	{#snippet footer()}
		<Button variant="primary" onclick={cancelConfirm}>Cancel</Button>
		<Button variant="secondary" onclick={executeDeleteImageFromDb}>Delete from index</Button>
	{/snippet}
</Modal>

<Modal
		isOpen={confirmAction?.type === "deleteFromSystem"}
		width="420px"
		title="Delete from system?"
		onClose={cancelConfirm}
>
	<p class="confirm-desc">
		<strong>This will permanently delete the image file from your computer.</strong>
		This action cannot be undone.
	</p>
	{#snippet footer()}
		<Button variant="primary" onclick={cancelConfirm}>Cancel</Button>
		<Button variant="secondary" onclick={executeDeleteImageFromSystem}>Delete file</Button>
	{/snippet}
</Modal>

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
		padding: 16px;
		border-bottom: var(--border-small) solid var(--primary-dark);
		flex-shrink: 0;
	}

	.sidebar-header h3 {
		margin: 0;
		color: var(--primary-very-light);
		font-size: 14px;
		font-weight: 600;
		text-transform: uppercase;
		letter-spacing: 1px;
	}

	.new-form {
		padding: 12px;
		border-bottom: var(--border-small) solid var(--primary-dark);
		display: flex;
		flex-direction: column;
		gap: 8px;
		flex-shrink: 0;
	}

	.error-message {
		font-size: 12px;
		color: var(--primary-danger);
		background: rgba(248, 113, 113, 0.1);
		border: 1px solid rgba(248, 113, 113, 0.3);
		padding: 8px 10px;
		border-radius: 4px;
	}

	.new-form input {
		background: rgba(0, 0, 0, 0.3);
		border: 1px solid rgba(124, 58, 237, 0.3);
		border-radius: 4px;
		color: var(--primary-very-light);
		padding: 6px 10px;
		font-size: 12px;
	}

	.new-form textarea {
		background: rgba(0, 0, 0, 0.3);
		border: 1px solid rgba(124, 58, 237, 0.3);
		border-radius: 4px;
		color: var(--primary-very-light);
		padding: 6px 10px;
		font-size: 12px;
		font-family: inherit;
		resize: vertical;
		min-height: 50px;
	}

	.new-form input:focus,
	.new-form textarea:focus {
		outline: none;
		border-color: var(--primary);
	}

	.collections-list {
		flex: 1;
		overflow-y: auto;
		display: flex;
		flex-direction: column;
		gap: 2px;
		padding: 8px;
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
		padding: 16px 20px;
		border-bottom: var(--border-small) solid var(--primary-dark);
		flex-shrink: 0;
		gap: 12px;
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
		color: var(--primary-very-light);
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

	.edit-body {
		padding: 20px 24px;
		display: flex;
		flex-direction: column;
		gap: 16px;
	}

	.edit-field {
		display: flex;
		flex-direction: column;
		gap: 6px;
	}

	.edit-field label {
		font-size: 12px;
		color: var(--primary-light);
		font-weight: 500;
		text-transform: uppercase;
		letter-spacing: 1px;
	}

	.edit-field input,
	.edit-field textarea {
		background: var(--background);
		border: var(--border-small) solid var(--primary-dark);
		border-radius: 7px;
		color: var(--primary-very-light);
		padding: 8px 12px;
		font-size: var(--font-small);
		outline: none;
		transition: border-color 0.2s;
		font-family: inherit;
	}

	.edit-field input:focus,
	.edit-field textarea:focus {
		border-color: var(--primary);
	}

	.confirm-desc {
		font-size: var(--font-small);
		color: var(--primary-very-light);
		line-height: 1.6;
		margin: 0;
	}

	.confirm-desc strong {
		color: var(--primary-very-light);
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