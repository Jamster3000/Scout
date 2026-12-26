<script lang="ts">
	import {convertFileSrc} from "@tauri-apps/api/core";
	import * as api from "#lib/api/index";
	import {modals} from "#lib/stores/modalStore";
	import Modal from "#components/ui/Modal.svelte";
	import Button from "#components/ui/Button.svelte";
	import Tooltip from "#components/ui/Tooltip.svelte";
	import {IconTrash, IconTrashX} from "@tabler/icons-svelte-runes";

	type DuplicatesData = { groups: string[][]; mode: "system" | "db" };

	let data = $derived(
			$modals.duplicates
					? (modals.getData("duplicates") as DuplicatesData | undefined)
					: undefined,
	);
	let groups = $derived(data?.groups ?? []);
	let mode = $derived<"system" | "db">(data?.mode === "system" ? "system" : "db");
	let isSystemMode = $derived(mode === "system");
	let removeCount = $derived(groups.reduce((a, g) => a + g.length - 1, 0));

	let removing = $state(false);

	function close() {
		if (removing) return;
		modals.close("duplicates");
	}

	async function handleRemove() {
		if (removing || groups.length === 0) return;
		removing = true;
		try {
			await api.removeDuplicates(mode);
			await api.getIndexedCount();
			modals.close("duplicates");
		} catch (e) {
			console.error("Failed to remove duplicates:", e);
		} finally {
			removing = false;
		}
	}
</script>

<Modal
		isOpen={$modals.duplicates}
		width="min(680px, 92vw)"
		title="Duplicates Found"
		onClose={close}
>
	<div class="dup-body">
		<div class="dup-summary">
			<span class="dup-summary-count">
				{groups.length} group{groups.length !== 1 ? "s" : ""} found —
				{removeCount} image{removeCount !== 1 ? "s" : ""} will be removed
			</span>
			<span class="dup-summary-mode" class:danger={isSystemMode}>
				{#if isSystemMode}
					<IconTrash size={16}/> Will permanently delete files from your system
				{:else}
					<IconTrashX size={16}/> Will remove from index only — files stay on your system
				{/if}
			</span>
		</div>

		<div class="dup-list">
			{#each groups.slice(0, 8) as group}
				<div class="dup-group">
					<div class="dup-group-images">
						{#each group as path, gi}
							<Tooltip
									text={gi === 0
									? `Keep: ${path}`
									: `${isSystemMode ? "Delete" : "Remove"}: ${path}`}
							>
								<div
										class="dup-img-wrap"
										class:dup-keep={gi === 0}
										class:dup-remove={gi !== 0}
								>
									<img
											src={convertFileSrc(path)}
											alt={path.split(/[\\/]/).pop() || path}
									/>
									<span class="dup-img-label">{gi === 0 ? "Keep" : "Remove"}</span>
								</div>
							</Tooltip>
						{/each}
					</div>
				</div>
			{/each}
			{#if groups.length > 8}
				<p class="more-groups-note">...and {groups.length - 8} more groups not shown</p>
			{/if}
		</div>
	</div>

	{#snippet footer()}
		<Tooltip text="Close without removing any duplicates">
			<Button variant="secondary" onclick={close} disabled={removing}>Cancel</Button>
		</Tooltip>
		<Tooltip
				text={isSystemMode
				? `Permanently delete ${removeCount} duplicate file${removeCount !== 1 ? "s" : ""} from disk`
				: `Remove ${removeCount} duplicate image${removeCount !== 1 ? "s" : ""} from Scout's index`}
		>
			<Button
					variant={isSystemMode ? "danger" : "primary"}
					onclick={handleRemove}
					disabled={removing || groups.length === 0}
			>
				{#if isSystemMode}
					<IconTrash size={18}/>
					{removing ? "Deleting..." : "Delete from System"}
				{:else}
					<IconTrashX size={18}/>
					{removing ? "Removing..." : "Remove from Index"}
				{/if}
			</Button>
		</Tooltip>
	{/snippet}
</Modal>

<style>
	.dup-body {
		display: flex;
		flex-direction: column;
		gap: 14px;
		width: 100%;
		text-align: left;
		box-sizing: border-box;
	}

	.more-groups-note {
		padding: 8px 0;
		margin: 0;
		text-align: center;
		font-size: 11px;
		color: var(--primary-light);
		line-height: 1.4;
	}

	.dup-summary {
		display: flex;
		flex-direction: column;
		gap: 6px;
		padding: 12px 14px;
		background: var(--scrim-soft);
		border-radius: 8px;
		border: var(--border-small) solid var(--primary-dark);
	}

	.dup-summary-count {
		font-size: var(--font-small);
		color: var(--text-color);
	}

	.dup-summary-mode {
		display: flex;
		align-items: center;
		gap: 6px;
		font-size: var(--font-xsmall);
		color: var(--primary-very-light);
	}

	.dup-summary-mode.danger {
		color: var(--primary-warn);
	}

	.dup-list {
		display: flex;
		flex-direction: column;
		gap: 10px;
		max-height: 50vh;
		overflow-y: auto;
		padding-right: 4px;
	}

	.dup-list::-webkit-scrollbar {
		width: 6px;
	}

	.dup-list::-webkit-scrollbar-track {
		background: transparent;
	}

	.dup-list::-webkit-scrollbar-thumb {
		background: var(--primary-tint-strong);
		border-radius: 3px;
	}

	.dup-list::-webkit-scrollbar-thumb:hover {
		background: var(--primary-tint-half);
	}

	.dup-group {
		background: var(--scrim-faint);
		border: var(--border-small) solid var(--primary-dark);
		border-radius: 8px;
		padding: 10px;
	}

	.dup-group-images {
		display: flex;
		gap: 8px;
		flex-wrap: wrap;
	}

	.dup-img-wrap {
		position: relative;
		width: 80px;
		height: 80px;
		border-radius: 6px;
		overflow: hidden;
		flex-shrink: 0;
	}

	.dup-img-wrap img {
		width: 100%;
		height: 100%;
		object-fit: cover;
		display: block;
	}

	.dup-img-wrap.dup-keep {
		border: var(--border-medium) solid var(--primary-success);
	}

	.dup-img-wrap.dup-remove {
		border: var(--border-medium) solid var(--primary-danger);
		opacity: 0.75;
	}

	.dup-img-label {
		position: absolute;
		bottom: 0;
		left: 0;
		right: 0;
		font-size: 9px;
		text-align: center;
		padding: 2px;
		font-family: var(--secondary-font), serif;
		font-weight: 600;
		letter-spacing: 1px;
		text-transform: uppercase;
	}

	.dup-keep .dup-img-label {
		background: var(--success-solid);
		color: var(--primary-dark-success);
	}

	.dup-remove .dup-img-label {
		background: var(--danger-solid);
		color: var(--primary-dark-danger);
	}
</style>