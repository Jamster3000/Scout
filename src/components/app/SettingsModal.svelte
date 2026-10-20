<script lang="ts">
	import {onMount} from "svelte";
	import * as api from "$lib/api/index";
	import {modals} from "$modalStore";
	import type {Model} from "$types/model";
	import type {AppSettings} from "$types/settings";

	let {
		settings,
		onSettingsChanged,
		onModelChanged,
		onRegenThumbnails,
		onDuplicateFind,
		onClearDatabase,
	}: {
		settings: AppSettings;
		onSettingsChanged: () => void;
		onModelChanged: (modelName: string) => void;
		onRegenThumbnails: () => void;
		onDuplicateFind: () => void;
		onClearDatabase: () => void;
	} = $props();

	let availableModels: Model[] = $state([]);
	let pendingModel: Model | null = $state(null);
	let showDropdown = $state(false);
	let thumbnailSizeChanged = $state(false);
	let selectContainer: HTMLElement | undefined = $state();

	function close() {
		pendingModel = null;
		showDropdown = false;
		modals.close("settings");
	}

	async function onSave(key: keyof AppSettings, value: string) {
		try {
			await api.setSettings(key, value);
			onSettingsChanged();
		} catch (e) {
			console.error("Failed to save setting:", e);
		}
	}

	function selectModel(model: Model) {
		showDropdown = false;
		if (model.id !== settings.model_family) pendingModel = model;
	}

	function cancelModelChange() {
		pendingModel = null;
	}

	async function confirmModelChange() {
		if (!pendingModel) return;
		const model = pendingModel;
		pendingModel = null;
		try {
			await api.setSettings("model_family", model.id);
			await api.setSettings("image_model", model.image_model);
			await api.setSettings("text_model", model.text_model);
			await api.reloadModels();
			onSettingsChanged();
			onModelChanged(model.name);
		} catch (e) {
			console.error("Failed to change model:", e);
		}
	}

	function runRegen() {
		close();
		onRegenThumbnails();
	}

	function runDuplicateFind() {
		close();
		onDuplicateFind();
	}

	function runClearDatabase() {
		close();
		onClearDatabase();
	}

	function handleKeydown(e: KeyboardEvent) {
		if (!$modals.settings || e.key !== "Escape") return;
		if (pendingModel) cancelModelChange();
		else close();
	}

	function handleWindowClick(e: MouseEvent) {
		if (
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
		<input
				type="checkbox"
				{checked}
				onchange={(e) => onToggle(e.currentTarget.checked)}
		/>
		<span class="checkbox-track">
			<span class="checkbox-thumb"></span>
			<svg class="checkbox-check" viewBox="0 0 10 8" fill="none"
			><polyline
					points="1 4 3.5 6.5 9 1"
					stroke="white"
					stroke-width="1.5"
					stroke-linecap="round"
					stroke-linejoin="round"
			/></svg
			>
		</span>
	</label>
{/snippet}

<svelte:window onkeydown={handleKeydown} onclick={handleWindowClick} />

{#if $modals.settings}
<div class="modal-backdrop" style="position: fixed; inset: 0;">
	<button
		type="button"
		class="backdrop-trigger"
		onclick={close}
		aria-label="Close settings"
		style="position: absolute; inset: 0; background: transparent; border: none; padding: 0; margin: 0; width: 100%; height: 100%; cursor: default;"
	></button>

	<div
		class="modal"
		role="dialog"
		aria-modal="true"
		aria-label="Settings"
		style="position: relative; z-index: 1;"
	>
		<div class="modal-header">
			<span class="modal-title">Settings</span>
			<button class="modal-close" onclick={close}>✕</button>
		</div>
		<div class="modal-body">
			<div class="settings-section">
				<span class="settings-section-title">Appearance</span>

				<div class="settings-row">
					<div class="settings-label">
						<span>Image layout</span>
						<span class="settings-hint">How search results are displayed</span>
					</div>
					<div class="toggle-group small">
						<button
							class="toggle-btn {settings.image_layout === 'grid' ? 'active' : ''}"
							onclick={() => onSave("image_layout", "grid")}
						>
							<svg
								width="13"
								height="13"
								viewBox="0 0 24 24"
								fill="none"
								stroke="currentColor"
								stroke-width="2"
								><rect x="3" y="3" width="7" height="7" /><rect
									x="14"
									y="3"
									width="7"
									height="7"
								/><rect x="3" y="14" width="7" height="7" /><rect
									x="14"
									y="14"
									width="7"
									height="7"
								/></svg
							>
							Grid
						</button>
						<button
							class="toggle-btn {settings.image_layout === 'masonry' ? 'active' : ''}"
							onclick={() => onSave("image_layout", "masonry")}
						>
							<svg
								width="13"
								height="13"
								viewBox="0 0 24 24"
								fill="none"
								stroke="currentColor"
								stroke-width="2"
								><rect x="3" y="3" width="7" height="10" /><rect
									x="14"
									y="3"
									width="7"
									height="6"
								/><rect x="3" y="16" width="7" height="5" /><rect
									x="14"
									y="12"
									width="7"
									height="9"
								/></svg
							>
							Masonry
						</button>
					</div>
				</div>

				<div class="settings-row">
					<div class="settings-label">
						<span>Thumbnail size</span>
						<span class="settings-hint"
							>Stored thumbnail resolution in pixels — changing requires
							re-indexing</span
						>
					</div>
					<div class="settings-input-wrap">
						<input
							type="number"
							class="settings-number-input"
							min="64"
							max="512"
							step="32"
							value={settings.thumbnail_size}
							oninput={(e) => {
								onSave("thumbnail_size", e.currentTarget.value);
								thumbnailSizeChanged = true;
							}}
						/>
						<span class="settings-unit">px</span>
						{#if thumbnailSizeChanged}
							<button class="btn btn-primary" onclick={runRegen}>
								Regen
							</button>
						{/if}
					</div>
				</div>

				<div class="settings-row">
					<div class="settings-label">
						<span>Excluded file types</span>
						<span class="settings-hint"
							>Comma-separated list (e.g., gif,tiff,svg)</span
						>
					</div>
					<div class="settings-input-wrap">
						<input
							type="text"
							class="input setting-input"
							value={settings.excluded_file_types || ""}
							placeholder="gif,tiff,svg"
							oninput={(e) =>
								onSave("excluded_file_types", e.currentTarget.value)}
						/>
					</div>
				</div>
			</div>

			<div class="settings-divider"></div>

			<div class="settings-section">
				<span class="settings-section-title">Models</span>

				<div class="settings-row">
					<div class="settings-label">
						<span>Embedding model</span>
						<span class="settings-hint"
							>Changes take effect after app restart. Requires re-indexing.</span
						>
					</div>
					<div class="settings-input-wrap">
						<div class="custom-select" bind:this={selectContainer}>
							<button
								class="custom-select-button"
								onclick={() => (showDropdown = !showDropdown)}
							>
								<span class="selected-text">
									{availableModels.find((m) => m.id === settings.model_family)?.name ??
										"Select model"}
								</span>
								<svg
									width="12"
									height="12"
									viewBox="0 0 24 24"
									fill="none"
									stroke="currentColor"
									stroke-width="2"
									><polyline points="6 9 12 15 18 9"></polyline></svg
								>
							</button>

							{#if showDropdown}
								<div class="custom-select-dropdown">
									{#each availableModels as model (model.id)}
										<button
											class="custom-select-option {settings.model_family === model.id ? 'selected' : ''}"
											onclick={() => selectModel(model)}
										>
											<span class="option-name">{model.name}</span>
											<span class="option-description">{model.description}</span>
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
						<span class="settings-hint"
							>Show a system notification when indexing finishes</span
						>
					</div>
					{@render toggle(settings.notify_on_complete === "1", (on) =>
						onSave("notify_on_complete", on ? "1" : "0"),
					)}
				</div>
			</div>

			<div class="settings-divider"></div>

			<div class="settings-section">
				<span class="settings-section-title">Deletion</span>

				<div class="settings-row">
					<div class="settings-label">
						<span>Prompt before removing from database</span>
						<span class="settings-hint"
							>Show confirmation dialog before removing an image from the
							index</span
						>
					</div>
					{@render toggle(settings.prompt_delete_db === "1", (on) =>
						onSave("prompt_delete_db", on ? "1" : "0"),
					)}
				</div>

				<div class="settings-row">
					<div class="settings-label">
						<span>Prompt before deleting from system</span>
						<span class="settings-hint"
							>Show confirmation dialog before permanently deleting a file</span
						>
					</div>
					{@render toggle(settings.prompt_delete_system === "1", (on) =>
						onSave("prompt_delete_system", on ? "1" : "0"),
					)}
				</div>
			</div>

			<div class="settings-divider"></div>

			<div class="settings-section">
				<span class="settings-section-title">Duplicates</span>

				<div class="settings-row">
					<div class="settings-label">
						<span>Find &amp; remove duplicates now</span>
						<span class="settings-hint"
							>Scan the current index for duplicate images and remove them</span
						>
					</div>
					<button class="btn btn-primary" onclick={runDuplicateFind}>
						Run now
					</button>
				</div>
			</div>

			<div class="settings-divider"></div>

			<div class="settings-section">
				<span class="settings-section-title">Danger Zone</span>

				<div class="settings-row">
					<div class="settings-label">
						<span>Clear entire database</span>
						<span class="settings-hint"
							>Remove all indexed images, embeddings, thumbnails, and feedback
							from the database. Files on disk are not deleted.</span
						>
					</div>
					<button class="btn btn-primary danger" onclick={runClearDatabase}>
						Clear Database
					</button>
				</div>
			</div>
		</div>

		{#if pendingModel}
			<div class="modal-backdrop-overlay" style="position: fixed; inset: 0; z-index: 10;">
				<button
					type="button"
					class="backdrop-trigger"
					onclick={cancelModelChange}
					aria-label="Cancel model configuration change"
					style="position: absolute; inset: 0; background: transparent; border: none; padding: 0; margin: 0; width: 100%; height: 100%; cursor: default;"
				></button>

				<div
					class="warning-modal"
					role="dialog"
					aria-modal="true"
					aria-label="Switch Model Warning"
					style="position: relative; z-index: 11;"
				>
					<div class="warning-header">
						<span>⚠️ Switch Model</span>
					</div>
					<div class="warning-body">
						<p>
							Switching models may require Scout to re-analyse your images —
							but if you've used this model before, it'll switch instantly.
						</p>
						<p>Your folders and collections won't be affected.</p>
					</div>
					<div class="warning-actions">
						<button class="btn btn-primary" onclick={cancelModelChange}>
							Cancel
						</button>
						<button class="btn btn-primary danger" onclick={confirmModelChange}>
							Switch Model
						</button>
					</div>
				</div>
			</div>
		{/if}
	</div>
</div>
{/if}

<style>
	.modal {
		min-width: calc(100% - 200px);
	}

	.modal-body {
		overflow-y: auto;
		padding: 0;
	}

	.settings-section {
		padding: 20px 24px;
		display: flex;
		flex-direction: column;
		gap: 18px;
	}

	.settings-section-title {
		font-family: var(--secondary-font),serif;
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

	.setting-input {
		padding-left: 15px;
		padding-right: 15px;
	}

	.settings-label span:first-child {
		font-size: var(--font-small);
		color: var(--primary-light);
	}

	.settings-hint {
		font-size: var(--font-very-small);
		color: var(--text-colour);
		line-height: 1.4;
	}

	.settings-divider {
		display: flex;
		height: 1px;
		border: var(--border-small) solid var(--primary-dark);
		margin-left: 20px;
		margin-right: 20px;
		background: var(--primary);
	}

	.toggle-group {
		display: flex;
		gap: 8px;
	}

	.toggle-group.small .toggle-btn {
		font-size: var(--font-small);
		padding: 7px 12px;
	}

	.toggle-btn {
		flex: 1;
		display: flex;
		align-items: center;
		justify-content: center;
		gap: 8px;
		padding: 10px;
		background: transparent;
		border: var(--border-small) solid var(--primary-dark);
		border-radius: 8px;
		color: var(--text-colour);
		cursor: pointer;
		transition: all 0.2s;
	}

	.toggle-btn.active {
		border-color: var(--primary);
		color: var(--text-colour);
		background: var(--header-background);
	}

	.toggle-btn:hover:not(.active) {
		border-color: var(--primary-dark);
		color: var(--text-colour);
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
		color: var(--text-colour);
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
		color: var(--text-colour);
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
		box-shadow: 0 1px 3px rgba(0, 0, 0, 0.4);
	}

	.custom-checkbox input:checked ~ .checkbox-track .checkbox-thumb {
		transform: translateX(16px);
		background: white;
	}

	.checkbox-check {
		position: absolute;
		width: 10px;
		height: 8px;
		left: 19px;
		opacity: 0;
		transition: opacity 0.2s;
	}

	.custom-checkbox input:checked ~ .checkbox-track .checkbox-check {
		opacity: 1;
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
		color: var(--text-colour);
		font-size: var(--font-small);
		cursor: pointer;
		transition: border-color 0.2s;
	}

	.custom-select-button:hover {
		border-color: var(--primary);
	}

	.custom-select-button:focus {
		outline: none;
		border-color: var(--primary);
	}

	.selected-text {
		flex: 1;
		text-align: left;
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
		box-shadow: 0 4px 12px rgba(0, 0, 0, 0.3);
	}

	.custom-select-option {
		display: block;
		width: 100%;
		padding: 12px;
		background: transparent;
		border: none;
		border-bottom: var(--border-small) solid var(--primary-dark);
		color: var(--text-colour);
		text-align: left;
		cursor: pointer;
		transition: background-color 0.2s;
	}

	.custom-select-option:last-child {
		border-bottom: none;
	}

	.custom-select-option:hover {
		background: rgba(124, 58, 237, 0.1);
	}

	.custom-select-option.selected {
		background: rgba(124, 58, 237, 0.2);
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
		color: var(--text-colour);
		line-height: 1.4;
		word-wrap: break-word;
		white-space: normal;
	}

	.modal-backdrop-overlay {
		position: fixed;
		inset: 0;
		background: rgba(0, 0, 0, 0.5);
		display: flex;
		align-items: center;
		justify-content: center;
		z-index: 300;
	}

	.warning-modal {
		background: var(--header-background);
		border: 1px solid var(--primary-dark);
		border-radius: 12px;
		max-width: 400px;
		box-shadow: 0 10px 40px rgba(0, 0, 0, 0.3);
	}

	.warning-header {
		padding: 16px 20px;
		border-bottom: 1px solid var(--primary-dark);
		font-weight: 600;
		color: var(--primary-light);
	}

	.warning-body {
		padding: 16px 20px;
		color: var(--text-colour);
		font-size: var(--font-small);
		line-height: 1.5;
	}

	.warning-body p {
		margin: 8px 0;
	}

	.warning-actions {
		padding: 12px 20px 16px;
		display: flex;
		gap: 8px;
		justify-content: flex-end;
	}

	@media (max-width: 680px) {
		.settings-row {
			flex-direction: column;
			align-items: flex-start;
			gap: 10px;
		}
	}
</style>
