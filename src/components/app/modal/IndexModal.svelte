<script lang="ts">
	import {open} from "@tauri-apps/plugin-dialog";
	import {fade, slide} from "svelte/transition";
	import {quintOut} from "svelte/easing";
	import {modals} from "$modalStore";
	import * as api from "$lib/api";
	import {isPermissionGranted, requestPermission, sendNotification} from "@tauri-apps/plugin-notification";
	import {IconFile, IconFolder, IconUpload} from "@tabler/icons-svelte-runes";
	import Modal from "$components/ui/Modal.svelte";
	import Button from "$components/ui/Button.svelte";
	import Tooltip from "$components/ui/Tooltip.svelte";

	type IndexMode = "folder" | "file";
	type IndexInit = { mode: IndexMode; path: string };

	let mode = $state<IndexMode>("folder");
	let path = $state("");
	let recursive = $state(true);
	let autoIndex = $state(false);

	let isOpen = $derived($modals.index);
	let isFolderMode = $derived(mode === "folder");
	let modeNoun = $derived(isFolderMode ? "folder" : "file");
	let pathTooltip = $derived(path || `No ${modeNoun} selected`);
	let browseTooltip = $derived(isFolderMode ? "Choose a folder to index" : "Choose an image file to index");
	let startTooltip = $derived(path ? "Begin indexing the selected path" : "Select a folder or file first");

	$effect(() => {
		if (!isOpen) return;
		const init = modals.getData("index") as IndexInit | undefined;
		mode = init?.mode ?? "folder";
		path = init?.path ?? "";
	});

	function close() {
		modals.close("index");
	}

	async function pickPath() {
		try {
			const selected = await open({
				directory: isFolderMode,
				multiple: false,
				title: isFolderMode ? "Select Folder" : "Select Image",
			});
			if (typeof selected === "string") path = selected;
		} catch (e) {
			console.error("Dialog failed:", e);
		}
	}

	async function notify(title: string, body: string) {
		try {
			let granted = await isPermissionGranted();
			if (!granted) {
				granted = (await requestPermission()) === "granted";
			}
			if (granted) {
				sendNotification({ title, body });
			}
		} catch (e) {
			console.error("Notification failed:", e);
		}
	}

	async function start() {
		if (!path.trim()) return;

		const targetPath = path;
		const shouldSaveFolder = isFolderMode;
		const shouldAutoIndex = autoIndex;
		close();

		try {
			if (shouldSaveFolder) {
				await api.saveFolder(targetPath, shouldAutoIndex);
			}

			const settings = await api.getSettings().catch(() => null);
			const notifyOnComplete = settings?.notify_on_complete === "1";

			await api.indexDirectory(targetPath, notifyOnComplete);
			await api.getIndexedCount();

			if (notifyOnComplete) {
				await notify("Scout", "Indexing complete");
			}
		} catch (e) {
			console.error("Indexing failed:", e);
		}
	}
</script>

{#snippet optionToggle(
		id: string,
		checked: boolean,
		title: string,
		hint: string,
		tooltip: string,
		onChange: (checked: boolean) => void,
)}
	<Tooltip text={tooltip} position="right">
		<label class="option-label" for={id}>
			<span class="custom-checkbox">
				<input
						{id}
						type="checkbox"
						{checked}
						onchange={(e) => onChange(e.currentTarget.checked)}
				/>
				<span class="checkbox-track">
					<span class="checkbox-thumb"></span>
				</span>
			</span>
			<span class="option-text">
				<span class="option-title">{title}</span>
				<span class="option-hint">{hint}</span>
			</span>
		</label>
	</Tooltip>
{/snippet}

<Modal isOpen={isOpen} width="60vw" title="Index Images" onClose={close}>
	<div class="index-body">
		<div class="toggle-group" role="group" aria-label="Index mode">
			<Tooltip text="Index an entire folder of images">
				<Button
						variant={isFolderMode ? "primary" : "secondary"}
						onclick={() => (mode = "folder")}
				>
					<IconFolder size={18} />
					Folder
				</Button>
			</Tooltip>
			<Tooltip text="Index a single image file">
				<Button
						variant={!isFolderMode ? "primary" : "secondary"}
						onclick={() => (mode = "file")}
				>
					<IconFile size={18} />
					Single File
				</Button>
			</Tooltip>
		</div>

		<div class="pick-row">
			<Tooltip text={pathTooltip} position="bottom">
				<div class="picked-path">
					{#if path}
						<span class="path-text">{path}</span>
					{:else}
						{#key mode}
							<span class="path-placeholder" in:fade={{ duration: 380 }}>
								No {modeNoun} selected...
							</span>
						{/key}
					{/if}
				</div>
			</Tooltip>
			<Tooltip text={browseTooltip}>
				<Button variant="secondary" onclick={pickPath}>
					<IconFolder size={16} />
					Browse...
				</Button>
			</Tooltip>
		</div>

		<div class="drop-zone" role="region" aria-label="Drop zone hint">
			<IconUpload size={18} />
			<span>Or drag and drop files anywhere on the app</span>
		</div>

		{#if isFolderMode}
			<div
					class="options"
					in:slide={{ duration: 440, easing: quintOut }}
					out:slide={{ duration: 280, easing: quintOut }}
			>
				{@render optionToggle(
						"recursive-check",
						recursive,
						"Include subfolders",
						"Recursively index all images inside nested folders",
						"Include images inside nested subdirectories",
						(v) => (recursive = v),
				)}
				{@render optionToggle(
						"auto-index-check",
						autoIndex,
						"Auto-index new images",
						"Automatically index new images found on app start",
						"Watch and index new images automatically when Scout starts",
						(v) => (autoIndex = v),
				)}
			</div>
		{/if}
	</div>

	{#snippet footer()}
		<Tooltip text="Cancel indexing">
			<Button variant="secondary" onclick={close}>Cancel</Button>
		</Tooltip>
		<Tooltip text={startTooltip}>
			<Button variant="primary" onclick={start} disabled={!path}>
				<IconUpload size={18} />
				Start Indexing
			</Button>
		</Tooltip>
	{/snippet}
</Modal>

<style>
	.index-body {
		display: flex;
		flex-direction: column;
		gap: 24px;
		width: 100%;
		box-sizing: border-box;
		align-items: stretch;
		text-align: left;
	}

	.toggle-group {
		display: flex;
		gap: 10px;
		width: 100%;
	}

	.toggle-group :global(.btn) {
		flex: 1;
	}

	.pick-row {
		display: flex;
		gap: 10px;
		align-items: center;
	}

	.picked-path {
		flex: 1;
		display: flex;
		align-items: center;
		padding: 10px 14px;
		background: var(--scrim-soft);
		border: var(--border-small) solid var(--primary-dark);
		border-radius: 8px;
		min-width: 0;
		overflow: hidden;
		cursor: default;
		height: 42px;
		box-sizing: border-box;
	}

	.path-text {
		font-size: var(--font-small);
		color: var(--text-color);
		overflow: hidden;
		text-overflow: ellipsis;
		white-space: nowrap;
		width: 100%;
		direction: rtl;
		text-align: left;
	}

	.path-placeholder {
		font-size: var(--font-small);
		color: var(--primary-very-light);
		opacity: 0.7;
	}

	.drop-zone {
		border: var(--border-small) dashed var(--primary-dark);
		border-radius: 8px;
		padding: 20px;
		display: flex;
		align-items: center;
		justify-content: center;
		gap: 12px;
		color: var(--primary-light);
		font-size: var(--font-small);
		background: var(--primary-tint-whisper);
	}

	.options {
		display: flex;
		flex-direction: column;
		gap: 20px;
		border-top: var(--border-small) solid var(--primary-dark);
		padding-top: 20px;
		overflow: hidden;
	}

	.option-label {
		display: flex;
		align-items: flex-start;
		gap: 14px;
		cursor: pointer;
		user-select: none;
	}

	.option-text {
		display: flex;
		flex-direction: column;
		gap: 2px;
	}

	.option-title {
		font-size: var(--font-medium);
		color: var(--text-color);
		font-weight: 500;
	}

	.option-hint {
		font-size: var(--font-small);
		color: var(--primary-very-light);
		line-height: 1.3;
	}

	.custom-checkbox {
		position: relative;
		flex-shrink: 0;
		margin-top: 2px;
	}

	.custom-checkbox input {
		position: absolute;
		opacity: 0;
		width: 100%;
		height: 100%;
		cursor: pointer;
		margin: 0;
		z-index: 1;
	}

	.checkbox-track {
		width: 36px;
		height: 20px;
		border-radius: 10px;
		background: var(--primary-dark);
		border: var(--border-small) solid var(--primary);
		position: relative;
		transition: all 0.3s ease;
		display: flex;
		align-items: center;
	}

	.custom-checkbox input:checked ~ .checkbox-track {
		background: var(--primary);
		border-color: var(--primary);
	}

	.checkbox-thumb {
		width: 14px;
		height: 14px;
		border-radius: 50%;
		background: var(--header-background);
		position: absolute;
		left: 2px;
		transition: all 0.3s ease;
		box-shadow: var(--shadow-soft);
	}

	.custom-checkbox input:checked ~ .checkbox-track .checkbox-thumb {
		transform: translateX(16px);
		background: white;
	}
</style>