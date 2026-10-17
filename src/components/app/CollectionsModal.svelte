<script lang="ts">
	import Gallery from "./Gallery.svelte";
	import Lightbox from "./Lightbox.svelte";
	import type { Collection } from "$types/collection";
	import * as api from "$lib/api/index";
	import { modals } from "$modalStore";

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

<svelte:window
	onkeydown={(e: KeyboardEvent) => {
		if (collectionIsOpen && e.key === "Escape") modals.close("collection");
	}}
/>

{#if collectionIsOpen}
	<div
		class="modal-backdrop"
		role="button"
		tabindex="0"
		aria-label="Close Collections Modal"
		onclick={(e: MouseEvent) => {
			if (e.target === e.currentTarget) modals.close("collection");
		}}
		onkeydown={(e: KeyboardEvent) => {
			if (e.key === "Enter" || e.key === " ") modals.close("collection");
		}}
	>
		<div class="collections-modal-content">
			<div class="collections-modal-header">
				<h2>Collections</h2>
				<button
					class="modal-close"
					type="button"
					onclick={() => (modals.close("collection"))}
					aria-label="Close modal"
				>
					<svg
						width="18"
						height="18"
						viewBox="0 0 24 24"
						fill="none"
						stroke="currentColor"
						stroke-width="2"
						><line x1="18" y1="6" x2="6" y2="18" /><line
							x1="6"
							y1="6"
							x2="18"
							y2="18"
						/></svg
					>
				</button>
			</div>

			<div class="collections-modal-body">
				<div class="collections-sidebar">
					<div class="sidebar-header">
						<h3>Collections</h3>
						<button
							class="btn btn-secondary"
							type="button"
							onclick={() => (newForm.open = !newForm.open)}
							title="New collection"
						>
							<svg
								width="14"
								height="14"
								viewBox="0 0 24 24"
								fill="none"
								stroke="currentColor"
								stroke-width="2"
								><line x1="12" y1="5" x2="12" y2="19" /><line
									x1="5"
									y1="12"
									x2="19"
									y2="12"
								/></svg
							>
						</button>
					</div>

					{#if newForm.open}
						<div class="new-form">
							{#if error}
								<div class="error-message" role="alert">
									{error}
								</div>
							{/if}
							<input
								type="text"
								placeholder="Collection name"
								bind:value={newForm.name}
								onkeydown={(e: KeyboardEvent) =>
									e.key === "Enter" && createCollection()}
							/>
							<textarea
								placeholder="Description (optional)"
								bind:value={newForm.description}
								rows="2"
							></textarea>
							<button
								class="btn-create"
								type="button"
								onclick={createCollection}
								disabled={loading || !newForm.name.trim()}
							>
								Create
							</button>
						</div>
					{/if}

					<div class="collections-list">
						{#each collections as collection (collection.id)}
							<button
								class="collection-item"
								type="button"
								class:active={selectedCollectionId ===
									collection.id}
								onclick={() => selectCollection(collection.id)}
							>
								<span class="collection-item-name"
									>{collection.name}</span
								>
							</button>
						{/each}
					</div>
				</div>

				<div class="collections-content">
					{#if selectedCollection}
						<div class="content-header">
							<div class="header-title">
								<h3>{selectedCollection.name}</h3>
								{#if selectedCollection.description}
									<p class="header-description">
										{selectedCollection.description}
									</p>
								{/if}
							</div>
							<div class="header-buttons">
								<button
									class="btn-action"
									type="button"
									onclick={editCollection}
									title="Edit collection name and description"
								>
									<svg
										width="14"
										height="14"
										viewBox="0 0 24 24"
										fill="none"
										stroke="currentColor"
										stroke-width="2"
										><path
											d="M11 4H4a2 2 0 00-2 2v14a2 2 0 002 2h14a2 2 0 002-2v-7"
										/><path
											d="M18.5 2.5a2.121 2.121 0 013 3L12 15l-4 1 1-4 9.5-9.5z"
										/></svg
									>
								</button>
								<button
									class="btn-action"
									type="button"
									onclick={clearCollectionImages}
									title="Remove all images from collection"
								>
									<svg
										width="14"
										height="14"
										viewBox="0 0 24 24"
										fill="none"
										stroke="currentColor"
										stroke-width="2"
										><polyline points="3 6 5 6 21 6" /><path
											d="M19 6l-1 14a2 2 0 01-2 2H8a2 2 0 01-2-2L5 6"
										/></svg
									>
								</button>
								<button
									class="btn-delete"
									type="button"
									onclick={deleteCollection}
									title="Delete collection"
								>
									<svg
										width="14"
										height="14"
										viewBox="0 0 24 24"
										fill="none"
										stroke="currentColor"
										stroke-width="2"
										><polyline points="3 6 5 6 21 6" /><path
											d="M19 6l-1 14a2 2 0 01-2 2H8a2 2 0 01-2-2L5 6"
										/><path d="M10 11v6" /><path
											d="M14 11v6"
										/></svg
									>
								</button>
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
											const newSet = new Set(
												selectedImagePaths,
											);
											if (newSet.has(path))
												newSet.delete(path);
											else newSet.add(path);
											selectedImagePaths = newSet;
										} else {
											selectedImagePaths = new Set([
												path,
											]);
											openLightbox(path);
										}
									}}
									onCardRightClick={(e, path, score) => {
										e.preventDefault();
										if (!selectedImagePaths.has(path)) {
											selectedImagePaths = new Set([
												path,
											]);
										}
										const menuW = 200;
										const menuH =
											selectedImagePaths.size > 1
												? 140
												: 160;
										const x =
											e.clientX + menuW >
											window.innerWidth
												? e.clientX - menuW
												: e.clientX;
										const y =
											e.clientY + menuH >
											window.innerHeight
												? e.clientY - menuH
												: e.clientY;
										contextMenu = { x, y, path };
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
							<div
								class="collection-context-menu"
								style="left:{contextMenu.x}px; top:{contextMenu.y}px"
								role="menu"
							>
								{#if selectedImagePaths.size > 1}
									<div class="ctx-header">
										{selectedImagePaths.size} images selected
									</div>
								{/if}
								<button
									type="button"
									onclick={() =>
										openLightbox(contextMenu!.path)}
									class="menu-item"
								>
									<svg
										width="12"
										height="12"
										viewBox="0 0 24 24"
										fill="none"
										stroke="currentColor"
										stroke-width="2"
										><rect
											x="3"
											y="3"
											width="18"
											height="18"
											rx="2"
										/><circle
											cx="8.5"
											cy="8.5"
											r="1.5"
										/><polyline
											points="21 15 16 10 5 21"
										/></svg
									>
									Open
								</button>
								<button
									type="button"
									onclick={() =>
										removeFromCollection(contextMenu!.path)}
									class="menu-item"
								>
									<svg
										width="12"
										height="12"
										viewBox="0 0 24 24"
										fill="none"
										stroke="currentColor"
										stroke-width="2"
										><polyline points="3 6 5 6 21 6" /><path
											d="M19 6l-1 14a2 2 0 01-2 2H8a2 2 0 01-2-2L5 6"
										/></svg
									>
									Remove from collection
								</button>
								<button
									type="button"
									onclick={() =>
										deleteImageFromDb(contextMenu!.path)}
									class="menu-item menu-warn"
								>
									<svg
										width="12"
										height="12"
										viewBox="0 0 24 24"
										fill="none"
										stroke="currentColor"
										stroke-width="2"
										><polyline points="3 6 5 6 21 6" /><path
											d="M19 6l-1 14a2 2 0 01-2 2H8a2 2 0 01-2-2L5 6"
										/></svg
									>
									Delete from database
								</button>
								<button
									type="button"
									onclick={() =>
										deleteImageFromSystem(
											contextMenu!.path,
										)}
									class="menu-item menu-danger"
								>
									<svg
										width="12"
										height="12"
										viewBox="0 0 24 24"
										fill="none"
										stroke="currentColor"
										stroke-width="2"
										><polyline points="3 6 5 6 21 6" /><path
											d="M19 6l-1 14a2 2 0 01-2 2H8a2 2 0 01-2-2L5 6"
										/><path d="M9 6V4h6v2" /></svg
									>
									Delete from system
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
	</div>
{/if}

{#if selectedImage}
	<Lightbox
		imagePath={selectedImage.path}
		score={selectedImage.score}
		onClose={() => (selectedImage = null)}
	/>
{/if}

{#if editing}
	<div
		class="modal-overlay"
		role="button"
		tabindex="0"
		aria-label="Cancel editing"
		onclick={(e: MouseEvent) => {
			if (e.target === e.currentTarget) cancelEditCollection();
		}}
		onkeydown={(e: KeyboardEvent) => {
			if (e.key === "Enter" || e.key === " ") cancelEditCollection();
		}}
	>
		<div class="edit-modal">
			<div class="edit-header">
				<h3>Edit Collection</h3>
				<button
					class="close-btn"
					type="button"
					onclick={cancelEditCollection}>✕</button
				>
			</div>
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
				<div class="edit-actions">
					<button
						class="btn btn-primary"
						type="button"
						onclick={cancelEditCollection}>Cancel</button
					>
					<button
						class="btn btn-primary"
						type="button"
						onclick={saveEditCollection}>Save</button
					>
				</div>
			</div>
		</div>
	</div>
{/if}

{#if confirmAction?.type === "deleteCollection"}
	<div
		class="modal-overlay"
		role="button"
		tabindex="0"
		aria-label="Cancel confirmation"
		onclick={(e: MouseEvent) => {
			if (e.target === e.currentTarget) cancelConfirm();
		}}
		onkeydown={(e: KeyboardEvent) => {
			if (e.key === "Enter" || e.key === " ") cancelConfirm();
		}}
	>
		<div class="confirm-box">
			<div class="confirm-icon danger">
				<svg
					width="20"
					height="20"
					viewBox="0 0 24 24"
					fill="none"
					stroke="currentColor"
					stroke-width="1.8"
					><polyline points="3 6 5 6 21 6" /><path
						d="M19 6l-1 14a2 2 0 01-2 2H8a2 2 0 01-2-2L5 6"
					/><path d="M9 6V4h6v2" /></svg
				>
			</div>
			<span class="confirm-title">Delete this collection?</span>
			<p class="confirm-desc">
				This will permanently delete the collection "<strong
					>{selectedCollection?.name}</strong
				>". Images will remain on disk and in the database.
			</p>
			<div class="confirm-actions">
				<button
					class="btn btn-primary"
					type="button"
					onclick={cancelConfirm}>Cancel</button
				>
				<button
					class="btn btn-primary danger"
					type="button"
					onclick={executeDeleteCollection}>Delete Collection</button
				>
			</div>
		</div>
	</div>
{/if}

{#if confirmAction?.type === "clearCollection"}
	<div
		class="modal-overlay"
		role="button"
		tabindex="0"
		aria-label="Cancel confirmation"
		onclick={(e: MouseEvent) => {
			if (e.target === e.currentTarget) cancelConfirm();
		}}
		onkeydown={(e: KeyboardEvent) => {
			if (e.key === "Enter" || e.key === " ") cancelConfirm();
		}}
	>
		<div class="confirm-box">
			<div class="confirm-icon warn">
				<svg
					width="20"
					height="20"
					viewBox="0 0 24 24"
					fill="none"
					stroke="currentColor"
					stroke-width="1.8"
					><polyline points="3 6 5 6 21 6" /><path
						d="M19 6l-1 14a2 2 0 01-2 2H8a2 2 0 01-2-2L5 6"
					/></svg
				>
			</div>
			<span class="confirm-title">Remove all images?</span>
			<p class="confirm-desc">
				This will remove all <strong>{collectionImages.length}</strong>
				image{collectionImages.length !== 1 ? "s" : ""} from this collection.
				Images will not be deleted from the database or system.
			</p>
			<div class="confirm-actions">
				<button
					class="btn btn-primary"
					type="button"
					onclick={cancelConfirm}>Cancel</button
				>
				<button
					class="btn btn-primary warn"
					type="button"
					onclick={executeClearCollection}>Remove All</button
				>
			</div>
		</div>
	</div>
{/if}

{#if confirmAction?.type === "removeFromCollection"}
	<div
		class="modal-overlay"
		role="button"
		tabindex="0"
		aria-label="Cancel confirmation"
		onclick={(e: MouseEvent) => {
			if (e.target === e.currentTarget) cancelConfirm();
		}}
		onkeydown={(e: KeyboardEvent) => {
			if (e.key === "Enter" || e.key === " ") cancelConfirm();
		}}
	>
		<div class="confirm-box">
			<div class="confirm-icon warn">
				<svg
					width="20"
					height="20"
					viewBox="0 0 24 24"
					fill="none"
					stroke="currentColor"
					stroke-width="1.8"
					><polyline points="3 6 5 6 21 6" /><path
						d="M19 6l-1 14a2 2 0 01-2 2H8a2 2 0 01-2-2L5 6"
					/></svg
				>
			</div>
			<span class="confirm-title">Remove from collection?</span>
			<p class="confirm-desc">
				This will remove this image from the collection. The image will
				remain in the database and on your system.
			</p>
			<div class="confirm-actions">
				<button
					class="btn btn-primary"
					type="button"
					onclick={cancelConfirm}>Cancel</button
				>
				<button
					class="btn btn-primary warn"
					type="button"
					onclick={executeRemoveFromCollection}>Remove</button
				>
			</div>
		</div>
	</div>
{/if}

{#if confirmAction?.type === "deleteFromDb"}
	<div
		class="modal-overlay"
		role="button"
		tabindex="0"
		aria-label="Cancel confirmation"
		onclick={(e: MouseEvent) => {
			if (e.target === e.currentTarget) cancelConfirm();
		}}
		onkeydown={(e: KeyboardEvent) => {
			if (e.key === "Enter" || e.key === " ") cancelConfirm();
		}}
	>
		<div class="confirm-box">
			<div class="confirm-icon warn">
				<svg
					width="20"
					height="20"
					viewBox="0 0 24 24"
					fill="none"
					stroke="currentColor"
					stroke-width="1.8"
					><polyline points="3 6 5 6 21 6" /><path
						d="M19 6l-1 14a2 2 0 01-2 2H8a2 2 0 01-2-2L5 6"
					/></svg
				>
			</div>
			<span class="confirm-title">Delete from database?</span>
			<p class="confirm-desc">
				This will remove this image from Scout's index. The image file
				will remain on your system.
			</p>
			<div class="confirm-actions">
				<button
					class="btn btn-primary"
					type="button"
					onclick={cancelConfirm}>Cancel</button
				>
				<button
					class="btn btn-primary warn"
					type="button"
					onclick={executeDeleteImageFromDb}>Delete from index</button
				>
			</div>
		</div>
	</div>
{/if}

{#if confirmAction?.type === "deleteFromSystem"}
	<div
		class="modal-overlay"
		role="button"
		tabindex="0"
		aria-label="Cancel confirmation"
		onclick={(e: MouseEvent) => {
			if (e.target === e.currentTarget) cancelConfirm();
		}}
		onkeydown={(e: KeyboardEvent) => {
			if (e.key === "Enter" || e.key === " ") cancelConfirm();
		}}
	>
		<div class="confirm-box">
			<div class="confirm-icon danger">
				<svg
					width="20"
					height="20"
					viewBox="0 0 24 24"
					fill="none"
					stroke="currentColor"
					stroke-width="1.8"
					><polyline points="3 6 5 6 21 6" /><path
						d="M19 6l-1 14a2 2 0 01-2 2H8a2 2 0 01-2-2L5 6"
					/><path d="M9 6V4h6v2" /></svg
				>
			</div>
			<span class="confirm-title">Delete from system?</span>
			<p class="confirm-desc">
				<strong
					>This will permanently delete the image file from your
					computer.</strong
				> This action cannot be undone.
			</p>
			<div class="confirm-actions">
				<button
					class="btn btn-primary"
					type="button"
					onclick={cancelConfirm}>Cancel</button
				>
				<button
					class="btn btn-primary danger"
					type="button"
					onclick={executeDeleteImageFromSystem}>Delete file</button
				>
			</div>
		</div>
	</div>
{/if}

<style>
	.collections-modal-content {
		background: var(--background);
		border: var(--border-small) solid var(--primary-dark);
		border-radius: 12px;
		width: 95%;
		height: 90vh;
		max-width: 1400px;
		display: flex;
		flex-direction: column;
		box-shadow: 0 16px 48px rgba(0, 0, 0, 0.6);
		overflow: hidden;
	}

	.collections-modal-header {
		display: flex;
		align-items: center;
		justify-content: space-between;
		padding: 16px 20px;
		border-bottom: var(--border-small) solid var(--primary-dark);
		flex-shrink: 0;
	}

	.collections-modal-header h2 {
		margin: 0;
		font-size: 16px;
		font-weight: 600;
		color: var(--primary-light);
		font-family: var(--secondary-font);
		letter-spacing: 3px;
		text-transform: uppercase;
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
		letter-spacing: 0.5px;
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

	.btn-create {
		background: var(--primary-dark);
		border: none;
		color: var(--primary-light);
		padding: 6px 10px;
		border-radius: 4px;
		font-size: 11px;
		font-weight: 600;
		cursor: pointer;
		transition: background 0.2s;
	}

	.btn-create:hover:not(:disabled) {
		background: var(--primary);
	}

	.btn-create:disabled {
		opacity: 0.5;
		cursor: not-allowed;
	}

	.collections-list {
		flex: 1;
		overflow-y: auto;
		display: flex;
		flex-direction: column;
		gap: 2px;
		padding: 8px;
	}

	.collection-item {
		background: transparent;
		border: 1px solid transparent;
		color: var(--primary-very-light);
		padding: 10px 12px;
		border-radius: 6px;
		cursor: pointer;
		text-align: left;
		font-size: var(--font-small);
		transition: all 0.15s;
		white-space: nowrap;
		overflow: hidden;
		text-overflow: ellipsis;
		flex-shrink: 0;
	}

	.collection-item:hover {
		background: rgba(124, 58, 237, 0.1);
		color: #c4b5fd;
	}

	.collection-item.active {
		background: rgba(124, 58, 237, 0.2);
		color: var(--primary-very-light);
		border-color: var(--primary);
	}

	.collection-item-name {
		display: block;
		overflow: hidden;
		text-overflow: ellipsis;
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

	.btn-action {
		background: none;
		border: var(--border-small) solid var(--primary-dark);
		color: var(--primary-very-light);
		cursor: pointer;
		padding: 6px;
		display: flex;
		align-items: center;
		justify-content: center;
		border-radius: 4px;
		transition: all 0.2s;
	}

	.btn-action:hover {
		background: rgba(124, 58, 237, 0.1);
		color: var(--primary-very-light);
		border-color: var(--primary);
	}

	.btn-delete {
		background: none;
		border: var(--border-small) solid transparent;
		color: var(--primary-very-light);
		cursor: pointer;
		padding: 6px;
		display: flex;
		align-items: center;
		justify-content: center;
		border-radius: 4px;
		transition: all 0.2s;
	}

	.btn-delete:hover {
		background: rgba(239, 68, 68, 0.1);
		color: var(--primary-danger);
		border-color: var(--primary-danger);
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
		letter-spacing: 0.5px;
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

	.modal-overlay {
		position: fixed;
		inset: 0;
		background: rgba(4, 4, 10, 0.75);
		display: flex;
		align-items: center;
		justify-content: center;
		z-index: 200;
		backdrop-filter: blur(4px);
	}

	.edit-modal {
		background: var(--background);
		border: var(--border-small) solid var(--primary-dark);
		border-radius: 12px;
		width: 440px;
		box-shadow:
			0 32px 80px rgba(0, 0, 0, 0.7),
			0 0 0 1px rgba(124, 58, 237, 0.1);
		overflow: hidden;
	}

	.edit-header {
		display: flex;
		align-items: center;
		justify-content: space-between;
		padding: 16px 20px;
		border-bottom: var(--border-small) solid var(--primary-dark);
	}

	.edit-header h3 {
		margin: 0;
		font-size: var(--font-medium);
		font-weight: 600;
		color: var(--primary-very-light);
	}

	.close-btn {
		background: none;
		border: none;
		color: var(--primary-very-light);
		cursor: pointer;
		font-size: var(--font-small);
		transition: color 0.2s;
	}

	.close-btn:hover {
		color: var(--primary-light);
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
		letter-spacing: 0.5px;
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

	.edit-actions {
		display: flex;
		gap: 8px;
		justify-content: flex-end;
		padding-top: 8px;
		border-top: var(--border-small) solid var(--primary-dark);
	}

	.confirm-box {
		background: var(--background);
		border: var(--border-small) solid var(--primary-dark);
		border-radius: 12px;
		width: 440px;
		padding: 24px;
		display: flex;
		flex-direction: column;
		gap: 16px;
		box-shadow: 0 32px 80px rgba(0, 0, 0, 0.8);
	}

	.confirm-icon {
		width: 48px;
		height: 48px;
		border-radius: 12px;
		display: flex;
		align-items: center;
		justify-content: center;
		flex-shrink: 0;
	}

	.confirm-icon.danger {
		background: rgba(239, 68, 68, 0.15);
		color: var(--primary-danger);
		border: var(--border-small) solid rgba(239, 68, 68, 0.3);
	}

	.confirm-icon.warn {
		background: rgba(251, 146, 60, 0.15);
		color: var(--primary-warn);
		border: var(--border-small) solid rgba(251, 146, 60, 0.3);
	}

	.confirm-title {
		font-size: var(--font-medium);
		font-weight: 600;
		color: var(--primary-very-light);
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

	.confirm-actions {
		display: flex;
		justify-content: flex-end;
		gap: 8px;
		padding-top: 12px;
		border-top: var(--border-small) solid var(--primary-dark);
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
