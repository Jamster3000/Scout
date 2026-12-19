<script lang="ts">
	import {onMount} from "svelte";
	import * as api from "$lib/api/index";
	import {modals} from "$modalStore";
	import {appSettings, type AppSettings} from "$lib/stores/settingsStore";
	import type {Model} from "$types/model";
	import Modal from "$components/ui/Modal.svelte";
	import Button from "$components/ui/Button.svelte";
	import Tooltip from "$components/ui/Tooltip.svelte";
	import {IconBorderAll, IconChevronRight, IconLayout2} from "@tabler/icons-svelte-runes";

	let availableModels: Model[] = $state([]);
	let showDropdown = $state(false);
	let thumbnailSizeChanged = $state(false);
	let findingDuplicates = $state(false);
	let duplicateStatus = $state<string | null>(null);
	let selectContainer: HTMLElement | undefined = $state();

	$effect(() => {
		if (!$modals.settings) return;
		thumbnailSizeChanged = false;
		duplicateStatus = null;
		loadSettings();
	});

	async function loadSettings() {
		try {
			const loaded = await api.getSettings();
			appSettings.set(loaded);
		} catch (e) {
			console.error("Failed to load settings:", e);
		}
	}

	function close() {
		showDropdown = false;
		modals.close("settings");
	}

	async function onSave(key: keyof AppSettings, value: string) {
		appSettings.update((s) => ({ ...s, [key]: value }));
		try {
			await api.setSettings(key, value);
		} catch (e) {
			console.error("Failed to save setting:", e);
		}
	}

	function selectModel(model: Model) {
		showDropdown = false;
		if (model.id === $appSettings.model_family) return;
		modals.open("confirmation", {
			title: "Switch Model",
			message:
					"Switching models may require Scout to re-analyse your images, but if you've used this model before it'll switch much quicker. Your folders and collections won't be affected.",
			confirmText: "Switch Model",
			confirmVariant: "danger",
			onConfirm: () => confirmModelChange(model),
		});
	}

	async function confirmModelChange(model: Model) {
		try {
			await api.setSettings("model_family", model.id);
			await api.setSettings("image_model", model.image_model);
			await api.setSettings("text_model", model.text_model);
			await api.reloadModels();
			appSettings.update((s) => ({
				...s,
				model_family: model.id,
				image_model: model.image_model,
				text_model: model.text_model,
			}));
		} catch (e) {
			console.error("Failed to change model:", e);
		}
	}

	async function runRegen() {
		thumbnailSizeChanged = false;
		close();
		try {
			await api.regenerateThumbnails(Number($appSettings.thumbnail_size));
		} catch (e) {
			console.error("Failed to regenerate thumbnails:", e);
		}
	}

	async function runDuplicateFind() {
		if (findingDuplicates) return;
		findingDuplicates = true;
		duplicateStatus = null;
		try {
			const groups = await api.getDuplicates();
			if (groups.length === 0) {
				duplicateStatus = "No duplicates found";
				return;
			}
			const mode =
					$appSettings.deduplicate_mode === "system" ? "system" : "db";
			modals.open("duplicates", { groups, mode });
			modals.close("settings");
		} catch (e) {
			console.error("Failed to find duplicates:", e);
			duplicateStatus = "Failed to scan for duplicates";
		} finally {
			findingDuplicates = false;
		}
	}

	function openClearDatabase() {
		modals.open("confirmation", {
			title: "Clear Database",
			message:
					"This will delete all indexed images, embeddings, thumbnails, and feedback from the database. Files on disk are not affected. This cannot be undone.",
			confirmText: "Clear Database",
			confirmVariant: "danger",
			onConfirm: executeClearDatabase,
		});
	}

	async function executeClearDatabase() {
		close();
		try {
			await api.clearDatabase();
		} catch (e) {
			console.error("Failed to clear database:", e);
		}
	}

	function handleWindowClick(e: MouseEvent) {
		if (
				showDropdown &&
				selectContainer &&
				e.target instanceof Node &&
				!selectContainer.contains(e.target)
		) {
			showDropdown = false;
		}
	}

	onMount(async () => {
		try {
			availableModels = await api.getAvailableModels();
		} catch (e) {
			console.error("Failed to load available models:", e);
		}
	});
</script>

{#snippet toggle(checked: boolean, onToggle: (on: boolean) => void)}
	<label class="custom-checkbox">
		<input type="checkbox" {checked} onchange={(e) => onToggle(e.currentTarget.checked)} />
		<span class="checkbox-track"><span class="checkbox-thumb"></span></span>
	</label>
{/snippet}

<svelte:window onclick={handleWindowClick} />

<Modal isOpen={$modals.settings} width="min(780px, 92vw)" title="Settings" onClose={close}>
	<div class="settings-body">
		<div class="settings-section">
			<span class="settings-section-title">Appearance</span>

			<div class="settings-row">
				<div class="settings-label">
					<span>Image layout</span>
					<span class="settings-hint">How search results are displayed</span>
				</div>
				<div class="toggle-group">
					<Tooltip text="Display results in an even square grid">
						<Button
								variant={$appSettings.image_layout === "grid" ? "primary" : "secondary"}
								fontSize="small"
								onclick={() => onSave("image_layout", "grid")}
						>
							<IconBorderAll size={18} /> Grid
						</Button>
					</Tooltip>
					<Tooltip text="Display results in a variable-height masonry layout">
						<Button
								variant={$appSettings.image_layout === "masonry" ? "primary" : "secondary"}
								fontSize="small"
								onclick={() => onSave("image_layout", "masonry")}
						>
							<IconLayout2 size={18} /> Masonry
						</Button>
					</Tooltip>
				</div>
			</div>

			<div class="settings-row">
				<div class="settings-label">
					<span>Thumbnail size</span>
					<span class="settings-hint">
						Stored thumbnail resolution in pixels — changing requires re-indexing
					</span>
				</div>
				<div class="settings-input-wrap">
					<Tooltip text="Thumbnail dimension in pixels (64–512)">
						<input
								type="number"
								class="settings-number-input"
								min="64"
								max="512"
								step="32"
								value={$appSettings.thumbnail_size}
								oninput={(e) => {
								onSave("thumbnail_size", e.currentTarget.value);
								thumbnailSizeChanged = true;
							}}
						/>
					</Tooltip>
					<span class="settings-unit">px</span>
					{#if thumbnailSizeChanged}
						<Tooltip text="Rebuild existing thumbnails at the new size">
							<Button variant="primary" fontSize="small" onclick={runRegen}>Regen</Button>
						</Tooltip>
					{/if}
				</div>
			</div>

			<div class="settings-row">
				<div class="settings-label">
					<span>Excluded file types</span>
					<span class="settings-hint">Comma-separated list (e.g., gif,tiff,svg)</span>
				</div>
				<div class="settings-input-wrap">
					<Tooltip text="File extensions to skip during indexing">
						<input
								type="text"
								class="setting-input"
								value={$appSettings.excluded_file_types || ""}
								placeholder="gif,tiff,svg"
								oninput={(e) => onSave("excluded_file_types", e.currentTarget.value)}
						/>
					</Tooltip>
				</div>
			</div>
		</div>

		<div class="settings-divider"></div>

		<div class="settings-section">
			<span class="settings-section-title">Models</span>

			<div class="settings-row">
				<div class="settings-label">
					<span>Embedding model</span>
					<span class="settings-hint">
						Changes take effect after app restart. Requires re-indexing.
					</span>
				</div>
				<div class="settings-input-wrap">
					<div class="custom-select" bind:this={selectContainer}>
						<Tooltip text="Choose the CLIP model used for image and text embeddings" position="left">
							<button
									type="button"
									class="custom-select-button"
									onclick={() => (showDropdown = !showDropdown)}
							>
								<span class="selected-text">
									{availableModels.find((m) => m.id === $appSettings.model_family)?.name ??
									"Select model"}
								</span>
								<IconChevronRight
										size={18}
										class={showDropdown ? "select-chevron open" : "select-chevron"}
								/>
							</button>
						</Tooltip>

						{#if showDropdown}
							<div class="custom-select-dropdown">
								{#each availableModels as model (model.id)}
									<button
											type="button"
											class="custom-select-option"
											class:selected={$appSettings.model_family === model.id}
											onclick={() => selectModel(model)}
									>
										<div class="option-name">{model.name}</div>
										<div class="option-description">{model.description}</div>
									</button>
								{/each}
							</div>
						{/if}
					</div>
				</div>
			</div>
		</div>

		<div class="settings-divider"></div>

		<div class="settings-section">
			<span class="settings-section-title">Notifications</span>
			<div class="settings-row">
				<div class="settings-label">
					<span>Notify on indexing complete</span>
					<span class="settings-hint">Show a system notification when indexing finishes</span>
				</div>
				<Tooltip text="Toggle desktop notifications when indexing completes" position="left">
					{@render toggle($appSettings.notify_on_complete === "1", (on) =>
							onSave("notify_on_complete", on ? "1" : "0"),
					)}
				</Tooltip>
			</div>
		</div>

		<div class="settings-divider"></div>

		<div class="settings-section">
			<span class="settings-section-title">Deletion</span>

			<div class="settings-row">
				<div class="settings-label">
					<span>Prompt before removing from database</span>
					<span class="settings-hint">
						Show confirmation dialog before removing an image from the index
					</span>
				</div>
				<Tooltip text="Ask for confirmation before unindexing images" position="left">
					{@render toggle($appSettings.prompt_delete_db === "1", (on) =>
							onSave("prompt_delete_db", on ? "1" : "0"),
					)}
				</Tooltip>
			</div>

			<div class="settings-row">
				<div class="settings-label">
					<span>Prompt before deleting from system</span>
					<span class="settings-hint">Show confirmation dialog before permanently deleting a file</span>
				</div>
				<Tooltip text="Ask for confirmation before permanently deleting files" position="left">
					{@render toggle($appSettings.prompt_delete_system === "1", (on) =>
							onSave("prompt_delete_system", on ? "1" : "0"),
					)}
				</Tooltip>
			</div>
		</div>

		<div class="settings-divider"></div>

		<div class="settings-section">
			<span class="settings-section-title">Duplicates</span>
			<div class="settings-row">
				<div class="settings-label">
					<span>Find &amp; remove duplicates now</span>
					<span class="settings-hint">
						{duplicateStatus ?? "Scan the current index for duplicate images and remove them"}
					</span>
				</div>
				<Tooltip text="Scan indexed images for duplicates" position="left">
					<Button
							variant="primary"
							fontSize="small"
							disabled={findingDuplicates}
							onclick={runDuplicateFind}
					>
						{findingDuplicates ? "Scanning..." : "Run now"}
					</Button>
				</Tooltip>
			</div>
		</div>

		<div class="settings-divider"></div>

		<div class="settings-section">
			<span class="settings-section-title">Danger Zone</span>
			<div class="settings-row">
				<div class="settings-label">
					<span>Clear entire database</span>
					<span class="settings-hint">
						Remove all indexed images, embeddings, thumbnails, and feedback from the database.
						Files on disk are not deleted.
					</span>
				</div>
				<Tooltip text="Wipe all indexed data from SQLite (files on disk stay)" position="left">
					<Button
							variant="danger"
							fontSize="small"
							onclick={openClearDatabase}
					>
						Clear Database
					</Button>
				</Tooltip>
			</div>
		</div>
	</div>
</Modal>

<style>
	.settings-body {
		width: 100%;
		max-height: 68vh;
		overflow-y: auto;
		display: flex;
		flex-direction: column;
		text-align: left;
		box-sizing: border-box;
	}

	.settings-body::-webkit-scrollbar {
		width: 6px;
	}

	.settings-body::-webkit-scrollbar-track {
		background: transparent;
	}

	.settings-body::-webkit-scrollbar-thumb {
		background: var(--primary-tint-strong);
		border-radius: 3px;
	}

	.settings-body::-webkit-scrollbar-thumb:hover {
		background: var(--primary-tint-half);
	}

	.settings-section {
		padding: 18px 20px;
		display: flex;
		flex-direction: column;
		gap: 16px;
	}

	.settings-section-title {
		font-family: var(--secondary-font), serif;
		font-size: var(--font-medium);
		font-weight: 600;
		letter-spacing: 2px;
		text-transform: uppercase;
		color: var(--primary-very-light);
	}

	.settings-row {
		display: flex;
		align-items: center;
		justify-content: space-between;
		gap: 24px;
	}

	.settings-label {
		display: flex;
		flex-direction: column;
		gap: 3px;
		flex: 1;
		min-width: 0;
	}

	.settings-label span:first-child {
		font-size: var(--font-small);
		color: var(--primary-light);
	}

	.settings-hint {
		font-size: var(--font-xsmall);
		color: var(--text-color);
		line-height: 1.4;
	}

	.setting-input {
		padding: 6px 12px;
		background: var(--header-background);
		border: var(--border-small) solid var(--primary-dark);
		border-radius: 7px;
		color: var(--text-color);
		font-size: var(--font-small);
		outline: none;
		transition: border-color 0.2s;
	}

	.setting-input:focus {
		border-color: var(--primary);
	}

	.settings-divider {
		height: 1px;
		margin: 0 20px;
		background: var(--primary-dark);
	}

	.toggle-group {
		display: flex;
		gap: 8px;
	}

	.settings-input-wrap {
		display: flex;
		align-items: center;
		gap: 6px;
		flex-shrink: 0;
	}

	.settings-number-input {
		width: 72px;
		padding: 6px 10px;
		background: var(--header-background);
		border: var(--border-small) solid var(--primary-dark);
		border-radius: 7px;
		color: var(--text-color);
		font-size: var(--font-small);
		outline: none;
		text-align: center;
		transition: border-color 0.2s;
	}

	.settings-number-input:focus {
		border-color: var(--primary);
	}

	.settings-number-input::-webkit-inner-spin-button {
		opacity: 0.4;
	}

	.settings-unit {
		font-size: 12px;
		color: var(--text-color);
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
		background: var(--header-background);
		border: 1px solid var(--primary-dark);
		position: relative;
		transition: all 0.25s;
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
		background: var(--primary-very-light);
		position: absolute;
		left: 2px;
		transition: all 0.25s;
		box-shadow: var(--shadow-soft);
	}

	.custom-checkbox input:checked ~ .checkbox-track .checkbox-thumb {
		transform: translateX(16px);
		background: white;
	}

	.custom-select {
		position: relative;
		width: 100%;
		min-width: 250px;
	}

	.custom-select-button {
		display: flex;
		align-items: center;
		justify-content: space-between;
		width: 100%;
		padding: 8px 12px;
		background: var(--header-background);
		border: var(--border-small) solid var(--primary-dark);
		border-radius: 7px;
		color: var(--text-color);
		font-size: var(--font-small);
		cursor: pointer;
		transition: border-color 0.2s;
	}

	.custom-select-button:hover,
	.custom-select-button:focus {
		outline: none;
		border-color: var(--primary);
	}

	.selected-text {
		flex: 1;
		text-align: left;
	}

	:global(.select-chevron) {
		transition: transform 0.2s ease;
		flex-shrink: 0;
	}

	:global(.select-chevron.open) {
		transform: rotate(90deg);
	}

	.custom-select-dropdown {
		position: absolute;
		top: 100%;
		left: 0;
		right: 0;
		background: var(--header-background);
		border: var(--border-small) solid var(--primary-dark);
		border-top: none;
		border-radius: 0 0 7px 7px;
		margin-top: -1px;
		z-index: 100;
		max-height: 300px;
		overflow-y: auto;
		box-shadow: var(--shadow-card);
	}

	.custom-select-option {
		display: block;
		width: 100%;
		padding: 12px;
		background: transparent;
		border: none;
		border-bottom: var(--border-small) solid var(--primary-dark);
		color: var(--text-color);
		text-align: left;
		cursor: pointer;
		transition: background-color 0.2s;
	}

	.custom-select-option:last-child {
		border-bottom: none;
	}

	.custom-select-option:hover {
		background: var(--primary-tint-soft);
	}

	.custom-select-option.selected {
		background: var(--primary-tint-medium);
		border-left: 2px solid var(--primary);
		padding-left: 10px;
	}

	.option-name {
		font-weight: 700;
		color: var(--primary-light);
		margin-bottom: 4px;
	}

	.option-description {
		font-size: 11px;
		color: var(--text-color);
		line-height: 1.4;
		word-wrap: break-word;
		white-space: normal;
	}

	@media (max-width: 680px) {
		.settings-row {
			flex-direction: column;
			align-items: flex-start;
			gap: 10px;
		}
	}
</style>