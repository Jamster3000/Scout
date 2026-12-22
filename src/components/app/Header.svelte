<script lang="ts">
	import {formatTime} from "$lib/format";
	import {appStore} from "$lib/stores/appStore";
	import {modals} from "$modalStore";
	import {searchStore} from "$lib/stores/searchStore";
	import Spinner from "$components/ui/Spinner.svelte";
	import {scheduleSearch, search} from "$lib/search";
	import Tooltip from "$components/ui/Tooltip.svelte";
	import Button from "$components/ui/Button.svelte";
	import {IconFolder, IconLibrary, IconMenu2, IconSearch, IconUpload, IconX} from "@tabler/icons-svelte-runes";

	let progressLabel = $derived.by(() => {
        const s = $appStore;
        if (!s.indexing) return s.status;
        const verb = s.status.startsWith("Re-indexing") ? "Re-indexing" : "Indexing";
        const base = s.indexTotal > 0 ? `${verb} ${s.indexDone} / ${s.indexTotal}` : `${verb}…`;
        return s.indexEstimatedMs ? `${base} · about ${formatTime(s.indexEstimatedMs)} left` : base;
    });

    function clearSearch() {
        searchStore.update(s => ({...s, query: ""}));
        search();
    }
</script>

<header>
    <div class="header-left">
        <div class="brand">
            <span class="brand-text">SCOUT</span>
            <div class="brand-line"></div>
        </div>
        <div class="header-meta">
            <span class="status-text" aria-live="polite">{progressLabel}</span>
            <span class="count-text">{$appStore.count} images indexed</span>
        </div>
    </div>

    <nav>
        {#if $appStore.indexing}
            <div class="status-pill active" role="status" aria-label="Indexing in progress">
                <Spinner/>
            </div>
        {/if}

        <div class="hide-sm">
            <Tooltip
                    text={$appStore.indexing
					? "Indexing images in the background; wait for it to finish before starting another scan"
					: "Open the index modal to add your images to Scout"}
            >
                <Button
                        variant="secondary"
                        onclick={() => modals.open("index", { mode: "folder", path: "" })}
                        disabled={$appStore.indexing}
                >
                    {#if $appStore.indexing}
                        Indexing…
                    {:else}
                        <IconUpload size={18}/>
                        Index Images
                    {/if}
                </Button>
            </Tooltip>
        </div>

        <div class="hide-sm">
            <Tooltip
                    text="View all folders that have been indexed, view stats per folder and remove entirely folders of images.">
                <Button variant="secondary" onclick={() => modals.open("manageFolders")}>
                    <IconFolder size={18}/>
                    Manage Folders
                </Button>
            </Tooltip>
        </div>

        <div class="hide-sm">
            <Tooltip text="View, create and add collections to organise your images">
                <Button variant="secondary" onclick={() => modals.open("collection")}>
                    <IconLibrary size={18}/>
                    Collections
                </Button>
            </Tooltip>
        </div>

        <div class="search-wrap">
            <span class="search-icon"><IconSearch size={18}/></span>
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
                    <Spinner/>
                </div>
			{:else if $searchStore.query}
				<button type="button" class="search-clear" aria-label="Clear search" onclick={clearSearch}>
					<IconX size={16} />
				</button>
			{/if}
		</div>

        <div class="hide-sm">
            <Tooltip text="Open settings">
                <Button
                        variant="secondary"
                        iconOnly
                        ariaLabel="Settings"
                        onclick={() => modals.open("settings")}
                >
			<span class="setting-icon" aria-hidden="true">
				<span class="bar bar1"></span>
				<span class="bar bar2"></span>
				<span class="bar bar1"></span>
			</span>
                </Button>
            </Tooltip>
        </div>

        <div class="show-sm">
            <Button
                    variant="secondary"
                    iconOnly
                    ariaLabel="Menu"
                    onclick={(e: MouseEvent) => {
			e.stopPropagation();
			appStore.update((s) => ({ ...s, showHamburger: !s.showHamburger }));
		}}
            >
                {#if $appStore.showHamburger}
                    <IconX size={18}/>
                {:else}
                    <IconMenu2 size={18}/>
                {/if}
            </Button>
        </div>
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
        font-family: var(--secondary-font), serif;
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

	.search-clear {
		position: absolute;
		right: 8px;
		z-index: 1;
		display: flex;
		align-items: center;
		justify-content: center;
		width: 24px;
		height: 24px;
		padding: 0;
		background: none;
		border: none;
		border-radius: 4px;
		color: var(--primary-very-light);
		cursor: pointer;
	}

	.search-clear:hover {
		color: var(--primary-light);
		background: rgba(124, 58, 237, 0.12);
	}

	.search-radar {
        position: absolute;
        right: 10px;
        width: 16px;
        height: 16px;
        flex-shrink: 0;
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

    .setting-icon {
        width: 18px;
        height: 18px;
        display: flex;
        flex-direction: column;
        align-items: center;
        justify-content: center;
        gap: 4px;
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

    .bar::before {
        content: "";
        width: 5px;
        height: 5px;
        background-color: var(--header-background);
        position: absolute;
        border-radius: 50%;
        border: var(--border-small) solid var(--primary-very-light);
        transition: all 0.3s;
    }

    .bar1::before {
        transform: translateX(-5px);
    }

    .bar2::before {
        transform: translateX(5px);
    }

    :global(.btn:hover) .bar {
        background-color: var(--primary-light);
    }

    :global(.btn:hover) .bar::before {
        background-color: var(--primary);
        border-color: var(--primary-light);
    }

    :global(.btn:hover) .bar1::before {
        transform: translateX(5px);
    }

    :global(.btn:hover) .bar2::before {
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