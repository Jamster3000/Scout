<script lang="ts">
    import {formatTime} from "$lib/format";
    import {appStore} from "$lib/stores/appStore"
    import {modals} from "$modalStore";
    import {searchStore} from "$lib/stores/searchStore";
    import Spinner from "$components/ui/Spinner.svelte";
    import {scheduleSearch} from "$lib/search";
    import {
        IconClock,
        IconFolder,
        IconLibrary,
        IconMenu2,
        IconSearch,
        IconUpload,
        IconX
    } from "@tabler/icons-svelte-runes"
</script>

{#snippet progressText()}
	{#if $appStore.indexTotal > 0}
		<span>{$appStore.indexDone} / {$appStore.indexTotal}</span>
	{:else}
		<span>Indexing...</span>
	{/if}
{/snippet}

<header>
	<div class="header-left">
		<div class="brand">
			<span class="brand-text">SCOUT</span>
			<div class="brand-line"></div>
		</div>
		<div class="header-meta">
			<span class="status-text">{$appStore.status}</span>
			<span class="count-text">{$appStore.count} images indexed</span>
		</div>
	</div>

	<nav>
		<div class="status-pill" class:active={$appStore.indexing || $appStore.status !== "Ready"}>
			{#if $appStore.indexing}
				<Spinner />
				{@render progressText()}
				{#if $appStore.indexTotal > 0 && $appStore.indexEstimatedMs}
					<span class="estimate-time">{formatTime($appStore.indexEstimatedMs)}</span>
				{/if}
			{:else if $appStore.status !== "Ready"}
				<span>{$appStore.status}</span>
			{/if}
		</div>

		<button
				class="btn btn-primary hide-sm"
				onclick={() => modals.open("index", { mode: "folder", path: "" })}
				disabled={$appStore.indexing}
		>
			{#if $appStore.indexing}
				<Spinner />
				{@render progressText()}
			{:else}
				<IconUpload size={18}/>
				Index Images
			{/if}
		</button>

		{#if $appStore.indexing && $appStore.indexEstimatedMs !== null}
			<div class="estimate-pill hide-sm">
				<IconClock size={18} />
				{formatTime($appStore.indexEstimatedMs)} left
			</div>
		{/if}

		<button class="btn btn-primary hide-sm" onclick={() => modals.open("manageFolders")}>
			<IconFolder size={18} />
			Manage Folders
		</button>

		<button class="btn btn-primary hide-sm" onclick={() => modals.open("collection")}>
			<IconLibrary size={18} />
			Collections
		</button>

		<div class="search-wrap">
			<span class="search-icon"><IconSearch size={18} /></span>
			<!-- TODO: Need a cross thing to get rid of the search query -->
			<input
					class="search-input input"
					value={$searchStore.query}
					placeholder="Search images..."
					oninput={(e) => {
						const val = (e.target as HTMLInputElement).value;
						searchStore.update(s => ({ ...s, query: val }));
						scheduleSearch();
					}}
					disabled={$appStore.indexing}
			/>
			{#if $searchStore.searching}
				<div class="search-radar">
					<Spinner />
				</div>
			{/if}
		</div>

		<button
				class="setting-btn hide-sm"
				title="Settings"
				aria-label="Settings"
				onclick={() => modals.open("settings")}
		>
			<span class="bar bar1"></span>
			<span class="bar bar2"></span>
			<span class="bar bar1"></span>
		</button>

		<button
				class="btn btn-secondary show-sm"
				aria-label="Menu"
				aria-expanded={$appStore.showHamburger}
				onclick={(e: MouseEvent) => {
				e.stopPropagation();
				appStore.update(s => ({ ...s, showHamburger: !s.showHamburger }));
			}}
		>
			{#if $appStore.showHamburger}
				<IconX />
			{:else}
				<IconMenu2 />
			{/if}
		</button>
	</nav>
</header>

<style>
	header {
		display: flex;
		align-items: center;
		justify-content: space-between;
		padding: 0 24px;
		min-height: 72px;
		background: var(--header-background);
		border-bottom: var(--border-small) solid var(--primary-dark);
		flex-shrink: 0;
		gap: 16px;
		overflow: hidden;
	}

	.header-left {
		display: flex;
		align-items: center;
		gap: 16px;
		flex-shrink: 0;
	}

	.brand {
		display: flex;
		flex-direction: column;
		gap: 3px;
		flex-shrink: 0;
	}

	.brand-text {
		font-family: var(--secondary-font),serif;
		font-size: var(--font-large);
		font-weight: 700;
		letter-spacing: 8px;
		color: var(--primary-light);
		line-height: 1;
	}

	.brand-line {
		height: 1px;
		background: linear-gradient(90deg, var(--primary), transparent);
		width: 100%;
	}

	.header-meta {
		display: flex;
		flex-direction: column;
		gap: 3px;
		border-left: var(--border-small) solid var(--primary-dark);
		padding-left: 16px;
	}

	.status-text {
		font-size: var(--font-xsmall);
		letter-spacing: 2px;
		color: var(--primary-very-light);
		text-transform: uppercase;
		font-weight: 500;
	}

	.count-text {
		font-size: var(--font-xsmall);
		color: var(--primary-very-light);
		letter-spacing: 1px;
	}

	.estimate-pill {
		display: flex;
		align-items: center;
		gap: 5px;
		padding: 5px 10px;
		background: rgba(124, 58, 237, 0.12);
		border: 1px solid var(--primary-dark);
		border-radius: 20px;
		font-size: var(--font-small);
		color: var(--primary-light);
		white-space: nowrap;
		flex-shrink: 0;
	}

	nav {
		display: flex;
		align-items: center;
		gap: 8px;
		flex: 1;
		justify-content: flex-end;
		min-width: 0;
		overflow: hidden;
	}

	.search-wrap {
		position: relative;
		display: flex;
		align-items: center;
		flex: 1;
		min-width: 120px;
		max-width: 320px;
	}

	.search-icon {
		position: absolute;
		left: 10px;
		color: var(--primary-very-light);
		pointer-events: none;
		z-index: 1;
	}

	.search-input {
		width: 100%;
	}

	.search-input:disabled {
		opacity: 0.3;
		cursor: not-allowed;
	}

	.search-radar {
		position: relative;
		width: 16px;
		height: 16px;
		flex-shrink: 0;
	}

	.search-radar {
		position: absolute;
		right: 10px;
	}

	.status-pill {
		display: none;
		align-items: center;
		gap: 6px;
		padding: 4px 10px;
		background: rgba(124, 58, 237, 0.12);
		border: var(--border-small) solid var(--primary-dark);
		border-radius: 20px;
		font-size: var(--font-small);
		color: var(--primary-light);
		white-space: nowrap;
		flex-shrink: 0;
		transition: all 0.2s;
	}

	.setting-btn {
		width: 34px;
		height: 34px;
		display: flex;
		flex-direction: column;
		align-items: center;
		justify-content: center;
		gap: 5px;
		background-color: var(--primary-dark);
		border-radius: 8px;
		cursor: pointer;
		border: var(--border-small) solid var(--primary-dark);
		transition:
				border-color 0.2s,
				background-color 0.2s;
		flex-shrink: 0;
	}

	.setting-btn:hover {
		border-color: var(--primary);
		background-color: var(--primary-dark);
	}

	.bar {
		width: 16px;
		height: 2px;
		background-color: var(--primary-very-light);
		display: flex;
		align-items: center;
		justify-content: center;
		position: relative;
		border-radius: 2px;
		transition: background-color 0.2s;
	}

	.setting-btn:hover .bar {
		background-color: var(--primary-light);
	}

	.bar::before {
		content: "";
		width: 5px;
		height: 5px;
		background-color: var(--primary-dark);
		position: absolute;
		border-radius: 50%;
		border: var(--border-small) solid var(--primary-very-light);
		transition: all 0.3s;
	}

	.setting-btn:hover .bar::before {
		background-color: var(--primary);
		border-color: var(--primary-light);
	}

	.bar1::before {
		transform: translateX(-5px);
	}

	.bar2::before {
		transform: translateX(5px);
	}

	.setting-btn:hover .bar1::before {
		transform: translateX(5px);
	}

	.setting-btn:hover .bar2::before {
		transform: translateX(-5px);
	}

	@media (max-width: 900px) {
		.header-meta {
			display: none;
		}

		.brand-text {
			font-size: var(--font-large);
			letter-spacing: 6px;
		}
	}

	@media (max-width: 680px) {
		.status-pill {
			display: flex;
		}

		.status-pill:not(.active) {
			display: none;
		}

		.hide-sm {
			display: none !important;
		}

		.show-sm {
			display: flex !important;
		}

		header {
			padding: 0 12px;
			gap: 8px;
			min-height: 56px;
		}

		.brand-text {
			font-size: var(--font-medium);
			letter-spacing: 5px;
		}

		.search-wrap {
			max-width: none;
		}
	}

	@media (min-width: 681px) {
		.show-sm {
			display: none !important;
		}
	}
</style>