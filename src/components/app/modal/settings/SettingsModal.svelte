<script lang="ts">
    import type {Component} from "svelte";
    import {onMount} from "svelte";
    import * as api from "#lib/api/index.ts";
    import {modals} from "#lib/stores/modalStore.ts";
    import {appSettings, settingCategories, settingDefs} from "#lib/stores/settingsStore.ts";
    import type {Model} from "#lib/types/model.ts";
    import Modal from "#components/ui/Modal.svelte";
    import Button from "#components/ui/Button.svelte";
    import SettingsSidebar from "#components/app/modal/settings/SettingsSidebar.svelte";
    import SettingsPanel from "#components/app/modal/settings/SettingsPanel.svelte";
    import AboutSection from "#components/app/modal/settings/AboutSection.svelte";
    import {searchStore} from "#lib/stores/searchStore.ts";

    const customSections: Record<string, Component> = {
        about: AboutSection,
    };

    let activeId = $state(settingCategories[0]?.id ?? "");
    let availableModels: Model[] = $state([]);
    let findingDuplicates = $state(false);
    let duplicateStatus = $state<string | null>(null);

    let active = $derived(settingCategories.find((c) => c.id === activeId));
    let defs = $derived(settingDefs.filter((d) => d.category === activeId));
    let CustomSection = $derived(customSections[activeId]);
    let currentModelName = $derived(
        availableModels.find((m) => m.id === $appSettings.model_family)?.name ?? "Not set",
    );

    $effect(() => {
        if (!$modals.settings) {
            activeId = settingCategories[0]?.id ?? "";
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
        modals.close("settings");
    }

    function openModelManager() {
        close();
        modals.open("modelManager");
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
</script>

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
                                <span class="hint">Current model: {currentModelName}. Download, switch or delete models.</span>
                            </div>
                            <Button variant="primary" fontSize="small" onclick={openModelManager}>Manage models</Button>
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

    .stack {
        display: flex;
        flex-direction: column;
        gap: 16px;
    }

    @media (max-width: 680px) {
        .settings {
            grid-template-columns: 1fr;
        }
    }
</style>