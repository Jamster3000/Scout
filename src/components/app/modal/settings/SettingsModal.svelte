<script lang="ts">
    import type {Component} from "svelte";
    import {onMount} from "svelte";
    import * as api from "#lib/api/index.ts";
    import {modals} from "#lib/stores/modalStore.ts";
    import {appSettings, settingCategories, settingDefs} from "#lib/stores/settingsStore.ts";
    import type {Model} from "#lib/types/model.ts";
    import Modal from "#components/ui/Modal.svelte";
    import Tooltip from "#components/ui/Tooltip.svelte";
    import Button from "#components/ui/Button.svelte";
    import SettingsSidebar from "#components/app/modal/settings/SettingsSidebar.svelte";
    import SettingsPanel from "#components/app/modal/settings/SettingsPanel.svelte";
    import AboutSection from "#components/app/modal/settings/AboutSection.svelte";
    import {IconChevronRight} from "@tabler/icons-svelte-runes";
    import {searchStore} from "#lib/stores/searchStore.ts";

    const customSections: Record<string, Component> = {
        about: AboutSection,
    };

    let activeId = $state(settingCategories[0]?.id ?? "");
    let availableModels: Model[] = $state([]);
    let showDropdown = $state(false);
    let selectContainer: HTMLElement | undefined = $state();
    let findingDuplicates = $state(false);
    let duplicateStatus = $state<string | null>(null);

    let active = $derived(settingCategories.find((c) => c.id === activeId));
    let defs = $derived(settingDefs.filter((d) => d.category === activeId));
    let CustomSection = $derived(customSections[activeId]);

    $effect(() => {
        if (!$modals.settings) {
            activeId = settingCategories[0]?.id ?? "";
            showDropdown = false;
        }
    });

    onMount(async () => {
        try {
            availableModels = await api.getAvailableModels();
        } catch (e) {
            console.error("Failed to load available models:", e);
        }
    });

    function close() {
        showDropdown = false;
        modals.close("settings");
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
            const mode = $appSettings.deduplicate_mode === "system" ? "system" : "db";
            modals.open("duplicates", {groups, mode});
            close();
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

            searchStore.update(s => ({
                ...s,
                results: [],
                visibleResults: [],
                thumbLoadedCount: 0
            }));

        } catch (e) {
            console.error("Failed to clear database:", e);
        }
    }

    function handleWindowClick(e: MouseEvent) {
        if (showDropdown && selectContainer && e.target instanceof Node && !selectContainer.contains(e.target)) {
            showDropdown = false;
        }
    }
</script>

<svelte:window onclick={handleWindowClick} />

<Modal
        isOpen={$modals.settings}
        width="min(920px, 94vw)"
        padding="none"
        center={false}
        onClose={close}
>
    <div class="settings">
        <SettingsSidebar categories={settingCategories} {activeId} onSelect={(id) => (activeId = id)} />

        <div class="content">
            {#if activeId === "models"}
                <section class="panel">
                    <h3 class="panel-title">{active?.label}</h3>
                    <div class="panel-group">
                        <div class="row">
                            <div class="text">
                                <span class="label">Embedding model</span>
                                <span class="hint">Changes take effect after app restart. Requires re-indexing.</span>
                            </div>
                            <div class="model-control" bind:this={selectContainer}>
                                <div class="custom-select">
                                    <Tooltip text="Choose the CLIP model used for image and text embeddings" position="left">
                                        <button type="button" class="custom-select-button" onclick={() => (showDropdown = !showDropdown)}>
											<span class="selected-text">
												{availableModels.find((m) => m.id === $appSettings.model_family)?.name ?? "Select model"}
											</span>
                                            <IconChevronRight size={18} class={showDropdown ? "select-chevron open" : "select-chevron"} />
                                        </button>
                                    </Tooltip>

                                    {#if showDropdown}
                                        <div class="custom-select-dropdown">
                                            {#each availableModels as model (model.id)}
                                                <button
                                                        type="button"
                                                        class={['custom-select-option', { selected: $appSettings.model_family === model.id }]}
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
                </section>
            {:else if CustomSection}
                <CustomSection />
            {:else if activeId === "data"}
                <div class="stack">
                    <SettingsPanel title={active?.label ?? ""} {defs} />

                    <div class="panel-group">
                        <div class="row">
                            <div class="text">
                                <span class="label">Find &amp; remove duplicates now</span>
                                <span class="hint">{duplicateStatus ?? "Scan the current index for duplicate images and remove them"}</span>
                            </div>
                            <Button variant="primary" fontSize="small" disabled={findingDuplicates} onclick={runDuplicateFind}>
                                {findingDuplicates ? "Scanning..." : "Run now"}
                            </Button>
                        </div>
                        <div class="row">
                            <div class="text">
                                <span class="label">Clear entire database</span>
                                <span class="hint">Remove all indexed images, embeddings, thumbnails, and feedback from the database. Files on disk are not deleted.</span>
                            </div>
                            <Button variant="danger" fontSize="small" onclick={openClearDatabase}>Clear Database</Button>
                        </div>
                    </div>
                </div>
            {:else}
                <SettingsPanel title={active?.label ?? ""} {defs} />
            {/if}
        </div>
    </div>
</Modal>

<style>
    .settings {
        display: grid;
        grid-template-columns: 200px 1fr;
        grid-template-rows: 100%;
        height: min(620px, 75vh);
        width: 100%;
        text-align: left;
    }

    .content {
        min-height: 0;
        overflow-y: auto;
        padding: 28px 32px;
        display: flex;
        flex-direction: column;
        min-width: 0;
    }

    .panel {
        display: flex;
        flex-direction: column;
        gap: 16px;
    }

    .panel-title {
        margin: 0;
        font-family: var(--secondary-font);
        font-size: var(--font-large);
        font-weight: 600;
        letter-spacing: 0.5px;
        color: var(--text-color);
    }

    .panel-group {
        border: var(--border-small) solid var(--primary-dark);
        border-radius: 10px;
        background: var(--scrim-faint);
    }

    .row {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 32px;
        padding: 24px 20px;
    }

    .text {
        display: flex;
        flex-direction: column;
        gap: 4px;
        min-width: 0;
    }

    .label {
        font-size: var(--font-medium);
        font-weight: 500;
        color: var(--text-color);
    }

    .hint {
        font-size: var(--font-small);
        color: var(--primary-very-light);
        line-height: 1.4;
    }

    .model-control {
        position: relative;
        flex-shrink: 0;
        width: 260px;
    }

    .custom-select {
        position: relative;
        width: 100%;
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

    @media (max-width: 680px) {
        .settings {
            grid-template-columns: 1fr;
        }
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
    .stack {
        display: flex;
        flex-direction: column;
        gap: 16px;
    }
</style>
