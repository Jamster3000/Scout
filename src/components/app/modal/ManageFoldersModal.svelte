<script lang="ts">
	import * as api from "$lib/api/index";
	import {modals} from "$modalStore";
	import type {Folder} from "$types/folder";
	import {IconChevronRight, IconFolder, IconPhoto, IconTrash, IconTrashX} from "@tabler/icons-svelte-runes";
	import Modal from "$components/ui/Modal.svelte";
	import Tooltip from "$components/ui/Tooltip.svelte";

	type ConfirmAction = { type: "unindex" | "delete"; folder: Folder };

	let folders: Folder[] = $state([]);
	let loading = $state(false);
	let confirmAction = $state<ConfirmAction | null>(null);
	let expandedPath = $state<string | null>(null);
	let isDelete = $derived(confirmAction?.type === "delete");

	let isOpen = $derived($modals.manageFolders);

	$effect(() => {
		if (isOpen) loadFolders();
	});
	//TODO: The folder names are gotten and paths look right, but information like total in the folder, etc. aren't correct
	//TODO: Implement a Search feature to search for folders

	function plural(n: number, word: string): string {
		return n === 1 ? word : `${word}s`;
	}

	function formatDate(unix: number | null): string {
		if (!unix) return "Never";
		return new Date(unix * 1000).toLocaleDateString(undefined, {
			year: "numeric",
			month: "short",
			day: "numeric",
			hour: "2-digit",
			minute: "2-digit",
		});
	}

	function basename(path: string): string {
		return path.replace(/\\/g, "/").split("/").pop() || path;
	}

	async function loadFolders() {
		loading = true;
		expandedPath = null;
		confirmAction = null;
		try {
			folders = await api.getWatchedFolders();
		} catch (e) {
			console.error("Failed to load folders:", e);
		}
		loading = false;
	}

	function close() {
		modals.close("manageFolders");
	}
	
	function cancelConfirm() {
		confirmAction = null;
	}

	async function toggleAutoIndex(folder: Folder, enabled: boolean) {
		try {
			await api.setFolderAutoIndex(folder.path, enabled);
			folders = folders.map((f) =>
					f.path === folder.path ? { ...f, auto_index: enabled } : f,
			);
		} catch (e) {
			console.error(e);
		}
	}

	async function executeConfirm() {
		if (!confirmAction) return;
		const { type, folder } = confirmAction;
		confirmAction = null;
		try {
			if (type === "unindex") {
				await api.unindexFolder(folder.path);
			} else {
				await api.deleteFolderFromSystem(folder.path);
			}
			folders = folders.filter((f) => f.path !== folder.path);
		} catch (e) {
			console.error(e);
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
			onCancel: cancelConfirm,
		});
	}
</script>

<Modal isOpen={isOpen} width="660px" title="Manage Folders" onClose={close}>
	<div class="manage-body">
		{#if loading}
			<div class="empty-state">
				<div class="mini-radar">
					<div class="mini-ring mr1"></div>
					<div class="mini-ring mr2"></div>
					<div class="mini-sweep"></div>
					<div class="mini-dot"></div>
				</div>
				<span>Loading folders...</span>
			</div>
		{:else if folders.length === 0}
			<div class="empty-state">
				<IconFolder size={32} />
				<span class="empty-text">No folders indexed yet</span>
				<span class="empty-hint">
					Add a folder using the Index Images button in the header
				</span>
			</div>
		{:else}
			<div class="folder-list">
				{#each folders as folder (folder.path)}
					{@const isExpanded = expandedPath === folder.path}
					{@const count = folder.image_count ?? 0}
					<div class="folder-card" class:expanded={isExpanded}>
						<div class="folder-row">
							<Tooltip text={isExpanded ? "Collapse folder details" : "Expand folder details"}>
								<button
										class="folder-expand-btn"
										aria-label={isExpanded ? "Collapse" : "Expand"}
										onclick={() => (expandedPath = isExpanded ? null : folder.path)}
										type="button"
								>
									<IconChevronRight class={isExpanded ? "chevron open" : "chevron"} />
								</button>
							</Tooltip>

							<div class="folder-icon">
								<IconFolder size={18} />
							</div>

							<div class="folder-info">
								<Tooltip text={folder.path} position="bottom">
									<span class="folder-name">{basename(folder.path)}</span>
								</Tooltip>
								<span class="folder-path" title={folder.path}>{folder.path}</span>
							</div>

							<div class="folder-stats">
								<Tooltip text={`${count} ${plural(count, "image")} indexed in this folder`}>
									<span class="stat-pill"><IconPhoto size={14} /> {count}</span>
								</Tooltip>
							</div>

							<div class="folder-controls">
								<Tooltip text="Automatically index new images added to this folder on startup">
									<label class="auto-index-toggle">
										<input
												type="checkbox"
												checked={folder.auto_index}
												onchange={(e) => toggleAutoIndex(folder, e.currentTarget.checked)}
										/>
										<span class="toggle-track"><span class="toggle-thumb"></span></span>
										<span class="toggle-label">Auto</span>
									</label>
								</Tooltip>

								<Tooltip text="Remove all images from index (files stay on disk)" position="left">
									<button
											class="icon-btn warn"
											aria-label="Remove all images from index"
											onclick={() => requestConfirm("unindex", folder)}
											type="button"
									>
										<IconTrash size={16} />
									</button>
								</Tooltip>
								<Tooltip text="Delete all image files from disk permanently" position="left">
									<button
											class="icon-btn danger"
											aria-label="Delete all image files from disk"
											onclick={() => requestConfirm("delete", folder)}
											type="button"
									>
										<IconTrashX size={16} />
									</button>
								</Tooltip>
							</div>
						</div>

						{#if isExpanded}
							<div class="folder-details">
								<div class="detail-row">
									<span class="detail-label">Full path</span>
									<span class="detail-value monospace">{folder.path}</span>
								</div>
								<div class="detail-row">
									<span class="detail-label">Last indexed</span>
									<span class="detail-value">{formatDate(folder.last_indexed)}</span>
								</div>
								<div class="detail-row">
									<span class="detail-label">Images indexed</span>
									<span class="detail-value accent">{count} {plural(count, "image")}</span>
								</div>
								{#if folder.last_image_path}
									<div class="detail-row">
										<span class="detail-label">Most recently indexed</span>
										<span class="detail-value monospace dim" title={folder.last_image_path}>
											{basename(folder.last_image_path)}
										</span>
									</div>
								{/if}
								<div class="detail-row">
									<span class="detail-label">Auto-index</span>
									<span
											class="detail-value"
											class:green={folder.auto_index}
											class:dim={!folder.auto_index}
									>
										{folder.auto_index ? "Enabled — watching for new images" : "Disabled"}
									</span>
								</div>
							</div>
						{/if}
					</div>
				{/each}
			</div>
		{/if}
	</div>
</Modal>

{#snippet confirmBody()}
	{#if confirmAction}
		<div class="confirm-content-inner">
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
			<div class="confirm-count">
				Affects <strong>{confirmAction.folder.image_count ?? 0}</strong>
				{plural(confirmAction.folder.image_count ?? 0, "indexed image")}
			</div>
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
		gap: 8px;
		box-sizing: border-box;
		text-align: left;
		padding-right: 4px;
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
		gap: 12px;
		padding: 48px 24px;
		color: var(--primary-very-light);
		text-align: center;
	}

	.empty-text {
		font-size: var(--font-medium);
		color: var(--text-color);
	}

	.empty-hint {
		font-size: var(--font-small);
		color: var(--primary-very-light);
		max-width: 340px;
		line-height: 1.6;
	}

	.folder-list {
		display: flex;
		flex-direction: column;
		gap: 8px;
		width: 100%;
	}

	.folder-card {
		background: var(--scrim-faint);
		border: var(--border-small) solid var(--primary-dark);
		border-radius: 10px;
		overflow: hidden;
		transition: border-color 0.2s;
	}

	.folder-row {
		display: flex;
		align-items: center;
		gap: 12px;
		padding: 12px 16px;
	}

	.folder-expand-btn {
		background: none;
		border: none;
		color: var(--primary-very-light);
		cursor: pointer;
		padding: 2px;
		flex-shrink: 0;
		display: flex;
		align-items: center;
		transition: color 0.2s, transform 0.2s;
	}

	.folder-expand-btn:hover {
		color: var(--text-color);
	}

	:global(.chevron) {
		transition: transform 0.2s ease;
	}

	:global(.chevron.open) {
		transform: rotate(90deg);
	}

	.folder-icon {
		color: var(--primary-light);
		flex-shrink: 0;
		display: flex;
		align-items: center;
	}

	.folder-info {
		flex: 1;
		min-width: 0;
		display: flex;
		flex-direction: column;
		gap: 2px;
	}

	.folder-name {
		font-size: var(--font-small);
		color: var(--text-color);
		font-weight: 500;
		white-space: nowrap;
		overflow: hidden;
		text-overflow: ellipsis;
	}

	.folder-path {
		font-size: var(--font-xsmall);
		color: var(--primary-very-light);
		white-space: nowrap;
		overflow: hidden;
		text-overflow: ellipsis;
		font-family: var(--secondary-font), serif;
	}

	.folder-stats {
		flex-shrink: 0;
	}

	.stat-pill {
		display: flex;
		align-items: center;
		gap: 6px;
		font-size: var(--font-xsmall);
		color: var(--primary-very-light);
		background: var(--primary-dark);
		border: var(--border-small) solid var(--primary-dark);
		padding: 4px 10px;
		border-radius: 12px;
	}

	.folder-controls {
		display: flex;
		align-items: center;
		gap: 10px;
		flex-shrink: 0;
	}

	.auto-index-toggle {
		display: flex;
		align-items: center;
		gap: 6px;
		cursor: pointer;
		user-select: none;
	}

	.auto-index-toggle input {
		position: absolute;
		opacity: 0;
		width: 0;
		height: 0;
		pointer-events: none;
	}

	.toggle-track {
		width: 32px;
		height: 18px;
		border-radius: 9px;
		background: var(--primary-dark);
		border: var(--border-small) solid var(--primary);
		position: relative;
		transition: all 0.3s;
		flex-shrink: 0;
	}

	.auto-index-toggle input:checked ~ .toggle-track {
		background: var(--primary);
		border-color: var(--primary);
	}

	.toggle-thumb {
		width: 12px;
		height: 12px;
		border-radius: 50%;
		background: var(--header-background);
		position: absolute;
		left: 2px;
		top: 2px;
		transition: all 0.3s;
	}

	.auto-index-toggle input:checked ~ .toggle-track .toggle-thumb {
		transform: translateX(14px);
		background: white;
	}

	.toggle-label {
		font-size: 11px;
		color: var(--primary-very-light);
		letter-spacing: 1px;
	}

	.icon-btn {
		width: 30px;
		height: 30px;
		border-radius: 6px;
		background: transparent;
		border: var(--border-small) solid var(--primary-dark);
		display: flex;
		align-items: center;
		justify-content: center;
		cursor: pointer;
		transition: all 0.2s;
		flex-shrink: 0;
	}

	.icon-btn.warn {
		color: var(--primary-warn);
	}

	.icon-btn.warn:hover {
		border-color: var(--primary-warn);
		background: var(--warn-tint);
	}

	.icon-btn.danger {
		color: var(--primary-danger);
	}

	.icon-btn.danger:hover {
		border-color: var(--primary-danger);
		background: var(--primary-danger-tint);
	}

	.folder-details {
		border-top: var(--border-small) solid var(--primary-dark);
		padding: 12px 16px 16px 48px;
		display: flex;
		flex-direction: column;
		gap: 10px;
		background: var(--scrim-mid);
	}

	.detail-row {
		display: flex;
		align-items: flex-start;
		gap: 16px;
		font-size: var(--font-small);
	}

	.detail-label {
		color: var(--primary-very-light);
		min-width: 150px;
		flex-shrink: 0;
		padding-top: 1px;
		font-size: var(--font-xsmall);
		letter-spacing: 1px;
	}

	.detail-value {
		color: var(--text-color);
		flex: 1;
		word-break: break-all;
		line-height: 1.5;
	}

	.detail-value.monospace {
		font-family: var(--secondary-font), serif;
		font-size: var(--font-xsmall);
		color: var(--primary-light);
	}

	.detail-value.accent {
		color: var(--primary-light);
	}

	.detail-value.green {
		color: var(--primary-success);
	}

	.detail-value.dim {
		color: var(--primary-very-light);
		opacity: 0.7;
	}

	.confirm-content-inner {
		display: flex;
		flex-direction: column;
		gap: 12px;
		width: 100%;
		text-align: left;
	}

	.confirm-desc {
		font-size: 13px;
		color: var(--primary-very-light);
		line-height: 1.6;
		margin: 0;
	}

	.confirm-desc :global(strong) {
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

	.confirm-count :global(strong) {
		color: var(--text-color);
	}

	.mini-radar {
		position: relative;
		width: 32px;
		height: 32px;
	}

	.mini-ring {
		position: absolute;
		border-radius: 50%;
		top: 50%;
		left: 50%;
		transform: translate(-50%, -50%);
		border: 1px solid var(--primary);
	}

	@keyframes sweep {
		from { transform: rotate(0deg); }
		to { transform: rotate(360deg); }
	}

	.mr1 {
		width: 32px;
		height: 32px;
	}

	.mr2 {
		width: 18px;
		height: 18px;
		border-color: var(--primary-tint-accent);
	}

	.mini-sweep {
		position: absolute;
		top: 50%;
		left: 50%;
		width: 16px;
		height: 2px;
		transform-origin: left center;
		background: linear-gradient(90deg, var(--primary), transparent);
		animation: sweep 1.5s linear infinite;
	}

	.mini-dot {
		position: absolute;
		width: 4px;
		height: 4px;
		background: var(--primary);
		border-radius: 50%;
		top: 50%;
		left: 50%;
		transform: translate(-50%, -50%);
		box-shadow: 0 0 6px var(--primary);
	}

	@media (max-width: 700px) {
		.folder-path {
			display: none;
		}

		.folder-stats {
			display: none;
		}

		.detail-label {
			min-width: 110px;
		}
	}
</style>