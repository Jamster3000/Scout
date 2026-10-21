<script lang="ts">
	import {open} from "@tauri-apps/plugin-dialog";
	import {modals} from "$modalStore";
	import {IconFile, IconFolder, IconUpload} from "@tabler/icons-svelte-runes";

	type IndexMode = "folder" | "file";
	type IndexInit = { mode: IndexMode; path: string };
	type IndexRequest = {
		mode: IndexMode;
		path: string;
		recursive: boolean;
		autoIndex: boolean;
	};

	let { onStart }: { onStart: (request: IndexRequest) => void } = $props();

	let mode = $state<IndexMode>("folder");
	let path = $state("");
	let recursive = $state(true);
	let autoIndex = $state(false);

	$effect(() => {
		if (!$modals.index) return;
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
				directory: mode === "folder",
				multiple: false,
				title: mode === "folder" ? "Select Folder" : "Select Image",
			});
			if (typeof selected === "string") path = selected;
		} catch (e) {
			console.error("Dialog failed:", e);
		}
	}

	function start() {
		close();
		onStart({ mode, path, recursive, autoIndex });
	}
</script>

{#if $modals.index}
	<div class="modal-backdrop" style="position: fixed; inset: 0;">
		<button
				type="button"
				class="backdrop-trigger"
				onclick={close}
				aria-label="Close indexing dialog"
				style="position: absolute; inset: 0; background: transparent; border: none; padding: 0; margin: 0; width: 100%; height: 100%; cursor: default;"
		></button>

		<div
				class="modal index-modal"
				role="dialog"
				aria-modal="true"
				aria-label="Index Images"
				style="position: relative; z-index: 1;"
		>
			<div class="modal-header">
				<span class="modal-title">Index Images</span>
				<button class="modal-close" onclick={close}>✕</button>
			</div>
			<div class="modal-body">
				<div class="toggle-group" role="group" aria-label="Index mode">
					<button
							class="btn btn-primary toggle-btn {mode === 'folder' ? 'active' : ''}"
							onclick={() => (mode = "folder")}
					>
						<IconFolder />
						Folder
					</button>
					<button
							class="btn btn-primary toggle-btn {mode === 'file' ? 'active' : ''}"
							onclick={() => (mode = "file")}
					>
						<IconFile />
						Single File
					</button>
				</div>

				<div class="pick-row">
					<div class="picked-path" title={path}>
						{#if path}
							<span class="path-text">{path}</span>
						{:else}
							<span class="path-placeholder"
							>No {mode === "folder" ? "folder" : "file"} selected</span
							>
						{/if}
					</div>
					<button class="btn btn-primary" onclick={pickPath}>
							<IconFolder size={16}/>
						Browse...
					</button>
				</div>

				<div class="drop-zone" role="region" aria-label="Drop zone hint">
					<IconUpload size={18}/>
					<span>Or drag and drop anywhere on the app</span>
				</div>

				{#if mode === "folder"}
					<div class="options">
						<label class="option-label" for="recursive-check">
							<span class="custom-checkbox">
								<input
										id="recursive-check"
										type="checkbox"
										checked={recursive}
										onchange={(e) => (recursive = e.currentTarget.checked)}
								/>
								<span class="checkbox-track">
									<span class="checkbox-thumb"></span>
								</span>
							</span>
							<span>
								<span>Include subfolders</span>
								<span class="option-hint"
								>Recursively index all images inside nested folders</span
								>
							</span>
						</label>
						<label class="option-label" for="auto-index-check">
							<span class="custom-checkbox">
								<input
										id="auto-index-check"
										type="checkbox"
										checked={autoIndex}
										onchange={(e) => (autoIndex = e.currentTarget.checked)}
								/>
								<span class="checkbox-track">
									<span class="checkbox-thumb"></span>
								</span>
							</span>
							<span>
								<span>Auto-index new images</span>
								<span class="option-hint"
								>Automatically index new images found on app start</span
								>
							</span>
						</label>
					</div>
				{/if}

				<div class="modal-footer">
					<button class="btn btn-primary" onclick={close}>Cancel</button>
					<button class="btn btn-primary" onclick={start} disabled={!path}>
						<IconUpload size={18}/>
						Start Indexing
					</button>
				</div>
			</div>
		</div>
	</div>
{/if}

<style>
	.toggle-group {
		display: flex;
		gap: 8px;
	}

	.toggle-btn {
		flex: 1;
		justify-content: center;
	}

	.pick-row {
		display: flex;
		gap: 10px;
		align-items: center;
		padding-bottom: 20px;
	}

	.picked-path {
		flex: 1;
		display: flex;
		align-items: center;
		padding: 10px 14px;
		background: var(--background);
		border: var(--border-small) solid var(--primary-dark);
		border-radius: 8px;
		min-width: 0;
		overflow: hidden;
		cursor: default;
	}

	.path-text {
		font-size: var(--font-small);
		color: var(--primary-very-light);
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
	}

	.drop-zone {
		border: var(--border-small) dashed var(--primary-dark);
		border-radius: 8px;
		padding: 20px;
		display: flex;
		align-items: center;
		justify-content: center;
		gap: 10px;
		color: var(--primary-light);
		font-size: var(--font-very-small);
	}

	.options {
		display: flex;
		flex-direction: column;
		gap: 14px;
		padding-top: 20px;
	}

	.option-label {
		display: flex;
		align-items: flex-start;
		gap: 12px;
		font-size: var(--font-small);
		color: var(--primary-light);
		cursor: pointer;
		user-select: none;
	}

	.option-hint {
		font-size: var(--font-very-small);
		color: var(--primary-very-light);
	}

	.custom-checkbox {
		position: relative;
		flex-shrink: 0;
		margin-top: 1px;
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
		border: 1px solid var(--primary);
		position: relative;
		transition: all 0.55s;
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
		transition: all 0.55s;
		box-shadow: 0 1px 3px rgba(0, 0, 0, 0.4);
	}

	.custom-checkbox input:checked ~ .checkbox-track .checkbox-thumb {
		transform: translateX(16px);
		background: white;
	}
	
	.modal-footer {
		display: flex;
		justify-content: flex-end;
		gap: 8px;
		padding-top: 16px;
		border-top: var(--border-small) solid var(--primary-dark);
		margin-top: 2px;
	}

	@media (max-width: 680px) {
		.index-modal {
			width: calc(100vw - 32px);
		}
	}
</style>
