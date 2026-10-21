<script lang="ts">
	import {IconFolder, IconLibrary, IconSettings, IconUpload} from "@tabler/icons-svelte-runes"

	let {
		indexing,
		onClose,
		onIndexClick,
		onSettingsClick,
		onManageFoldersClick,
		onCollectionsClick,
	}: {
		indexing: boolean;
		onClose: () => void;
		onIndexClick: () => void;
		onSettingsClick: () => void;
		onManageFoldersClick: () => void;
		onCollectionsClick: () => void;
	} = $props();

	function handleKeydown(e: KeyboardEvent) {
		if (e.key === "Escape") onClose();
	}
</script>

<div
	class="hamburger-menu"
	role="menu"
	tabindex="-1"
	onclick={(e: MouseEvent) => e.stopPropagation()}
	onkeydown={handleKeydown}
>
	<button
		class="h-menu-item"
		role="menuitem"
		onclick={onIndexClick}
		disabled={indexing}
	>
		<IconUpload size={18}/>
		Index Images
	</button>
	<button class="h-menu-item" role="menuitem" onclick={onManageFoldersClick}>
		<IconFolder size={18}/>
		Manage Folders
	</button>
	<button class="h-menu-item" role="menuitem" onclick={onCollectionsClick}>
		<IconLibrary size={18}/>
		Collections
	</button>
	<div class="h-menu-divider" role="separator"></div>
	<button class="h-menu-item" role="menuitem" onclick={onSettingsClick}>
		<IconSettings size={18} />
		Settings
	</button>
</div>

<style>
	.hamburger-menu {
		position: absolute;
		top: 72px;
		right: 12px;
		background: var(--background);
		border: var(--border-small) solid var(--primary-dark);
		border-radius: 10px;
		padding: 6px;
		min-width: 200px;
		box-shadow:
			0 16px 48px rgba(0, 0, 0, 0.6),
			0 0 0 1px rgba(124, 58, 237, 0.1);
		display: flex;
		flex-direction: column;
		gap: 1px;
		z-index: 150;
	}

	.h-menu-item {
		display: flex;
		align-items: center;
		gap: 10px;
		padding: 10px 12px;
		border-radius: 6px;
		background: transparent;
		border: none;
		color: var(--primary-very-light);
		font-size: var(--font-small);
		cursor: pointer;
		text-align: left;
		transition:
			background 0.15s,
			color 0.15s;
		width: 100%;
	}

	.h-menu-item:hover:not(:disabled) {
		background: rgba(124, 58, 237, 0.1);
		color: var(--text-colour);
	}

	.h-menu-item:disabled {
		opacity: 0.3;
		cursor: not-allowed;
	}

	.h-menu-divider {
		height: 1px;
		background: var(--primary-dark);
		margin: 4px 0;
	}

	@media (max-width: 680px) {
		.hamburger-menu {
			top: 56px;
		}
	}
</style>
