<script lang="ts">
	import * as api from "$lib/api/index";
	import {modals} from "$modalStore";
	import {plural} from "$lib/format";
	import type {Folder} from "$types/folder";
	import {IconFolder} from "@tabler/icons-svelte-runes";
	import Modal from "$components/ui/Modal.svelte";
	import Spinner from "$components/ui/Spinner.svelte";
	import FolderCard from "$components/app/modal/ManageFolders/FolderCard.svelte";

	type ConfirmAction = { type: "unindex" | "delete"; folder: Folder };

	let folders = $state<Folder[]>([]);
	let loading = $state(false);
	let expandedPath = $state<string | null>(null);
	let confirmAction = $state<ConfirmAction | null>(null);

	let isOpen = $derived($modals.manageFolders);
	let isDelete = $derived(confirmAction?.type === "delete");

	$effect(() => {
		if (isOpen) loadFolders();
	});

	//TODO: The folder names are gotten and paths look right, but information like total in the folder, etc. aren't correct
	//TODO: Implement a Search feature to search for folders
	//TODO: Consider using `svelte virtual`

	async function loadFolders() {
		loading = true;
		expandedPath = null;
		confirmAction = null;
		try {
			folders = await api.getWatchedFolders();
		} catch (e) {
			console.error("Failed to load folders:", e);
		} finally {
			loading = false;
		}
	}

	function close() {
		modals.close("manageFolders");
	}

	function toggleExpanded(path: string) {
		expandedPath = expandedPath === path ? null : path;
	}

	async function toggleAutoIndex(folder: Folder, enabled: boolean) {
		try {
			await api.setFolderAutoIndex(folder.path, enabled);
			folders = folders.map((f) => (f.path === folder.path ? { ...f, auto_index: enabled } : f));
		} catch (e) {
			console.error("Failed to update auto-index:", e);
		}
	}

	function requestConfirm(type: ConfirmAction["type"], folder: Folder) {
		confirmAction = { type, folder };
		modals.open("confirmation", {
			title: type === "delete" ? "Delete files from system?" : "Remove from index?",
			body: confirmBody,
			confirmText: type === "delete" ? "Delete files" : "Remove from index",
			confirmVariant: type === "delete" ? "danger" : "primary",
			onConfirm: executeConfirm,
			onCancel: () => (confirmAction = null),
		});
	}

	async function executeConfirm() {
		if (!confirmAction) return;
		const { type, folder } = confirmAction;
		try {
			if (type === "unindex") {
				await api.unindexFolder(folder.path);
			} else {
				await api.deleteFolderFromSystem(folder.path);
			}
			folders = folders.filter((f) => f.path !== folder.path);
		} catch (e) {
			console.error("Folder action failed:", e);
		} finally {
			confirmAction = null;
		}
	}
</script>

<Modal isOpen={isOpen} width="60vw" title="Manage Folders" onClose={close}>
	<div class="manage-body">
		{#if loading}
			<div class="empty-state">
				<Spinner large={true} />
				<span class="empty-state-loading">Loading folders...</span>
			</div>
		{:else if folders.length === 0}
			<div class="empty-state">
				<IconFolder size={32} />
				<span class="empty-text">No folders indexed yet</span>
				<span class="empty-hint">Add a folder using the Index Images button in the header</span>
			</div>
		{:else}
			<div class="folder-list">
				{#each folders as folder (folder.path)}
					<FolderCard
							{folder}
							expanded={expandedPath === folder.path}
							onToggleExpand={() => toggleExpanded(folder.path)}
							onAutoIndexChange={(enabled) => toggleAutoIndex(folder, enabled)}
							onUnindex={() => requestConfirm("unindex", folder)}
							onDelete={() => requestConfirm("delete", folder)}
					/>
				{/each}
			</div>
		{/if}
	</div>
</Modal>

{#snippet confirmBody()}
	{#if confirmAction}
		{@const count = confirmAction.folder.image_count ?? 0}
		<div class="confirm-content">
			<p class="confirm-desc">
				{#if isDelete}
					This will <strong>permanently delete all image files</strong> inside this folder
					from your disk and remove them from the index.
					<strong>This cannot be undone.</strong>
				{:else}
					This will remove all images inside this folder from Scout's index.
					The files will remain on your disk.
				{/if}
			</p>
			<div class="confirm-path">{confirmAction.folder.path}</div>
			<p class="confirm-count">
				Affects <strong>{count}</strong> {plural(count, "indexed image")}
			</p>
		</div>
	{/if}
{/snippet}

<style>
	.manage-body {
		display: flex;
		flex-direction: column;
		width: 100%;
		max-height: 60vh;
		overflow-y: auto;
		padding-right: 4px;
		text-align: left;
	}

	.manage-body::-webkit-scrollbar {
		width: 6px;
	}

	.manage-body::-webkit-scrollbar-track {
		background: transparent;
	}

	.manage-body::-webkit-scrollbar-thumb {
		background: var(--primary-tint-strong);
		border-radius: 3px;
	}

	.manage-body::-webkit-scrollbar-thumb:hover {
		background: var(--primary-tint-half);
	}

	.empty-state {
		display: flex;
		flex-direction: column;
		align-items: center;
		justify-content: center;
		gap: 32px;
		padding: 48px 24px;
		color: var(--primary-very-light);
		text-align: center;
	}

	.empty-state-loading,
	.empty-text {
		font-size: var(--font-medium);
	}

	.empty-text {
		color: var(--text-color);
	}

	.empty-hint {
		font-size: var(--font-small);
		max-width: 340px;
		line-height: 1.6;
	}

	.folder-list {
		display: flex;
		flex-direction: column;
		gap: 8px;
		width: 100%;
	}

	.confirm-content {
		display: flex;
		flex-direction: column;
		gap: 12px;
		text-align: left;
	}

	.confirm-desc {
		font-size: 13px;
		color: var(--primary-very-light);
		line-height: 1.6;
	}

	.confirm-desc :global(strong),
	.confirm-count :global(strong) {
		color: var(--text-color);
	}

	.confirm-path {
		font-size: var(--font-xsmall);
		color: var(--primary-light);
		background: var(--background);
		border: var(--border-small) solid var(--primary-dark);
		padding: 8px 12px;
		border-radius: 6px;
		word-break: break-all;
	}

	.confirm-count {
		font-size: var(--font-xsmall);
		color: var(--primary-very-light);
	}
</style>