<script lang="ts">
    import Button from "$components/ui/Button.svelte";
    import Modal from "$components/ui/Modal.svelte";
    import Tooltip from "$components/ui/Tooltip.svelte";
    import * as api from "$lib/api";
    import {collectionStore, loadCollections} from "$lib/stores/collectionStore";

    let {
        isOpen = false,
        onClose
    }: {
        isOpen: boolean;
        onClose: () => void;
    } = $props();

    let name = $state("");
    let description = $state("");
    let loading = $state(false);
    let error: string | null = $state(null);

    // Reset fields when opening
    $effect(() => {
        if (isOpen) {
            name = "";
            description = "";
            error = null;
        }
    });

    function showError(message: string, duration: number) {
        error = message;
        setTimeout(() => (error = null), duration);
    }

    async function createCollection() {
        const trimmedName = name.trim();
        if (!trimmedName) return;

        if ($collectionStore.collections.some((c) => c.name.toLowerCase() === trimmedName.toLowerCase())) {
            showError("A collection with this name already exists", 3000);
            return;
        }

        loading = true;
        const trimmedDesc = description.trim() || null;
        try {
            await api.createCollection(trimmedName, trimmedDesc);
            await loadCollections();
            onClose();
        } catch (e) {
            console.error("Failed to create collection:", e);
            const message = String(e);

            if (message.includes("UNIQUE constraint")) {
                showError("A collection with this name already exists", 4000);
            } else if (message.includes("database is locked")) {
                showError("Database is busy, please try again", 4000);
            } else {
                showError(`Error: ${e}`, 4000);
            }
        } finally {
            loading = false;
        }
    }
</script>

<Modal {isOpen} width="480px" title="Create Collection" onClose={onClose}>
    <div class="form-body">
        {#if error}
            <div class="error-message" role="alert">{error}</div>
        {/if}
        <div class="edit-field">
            <label for="create-name-input">Name</label>
            <Tooltip text="Enter a unique name for the collection" position="bottom">
                <input
                        id="create-name-input"
                        type="text"
                        bind:value={name}
                        placeholder="Collection name"
                        onkeydown={(e: KeyboardEvent) => e.key === "Enter" && createCollection()}
                />
            </Tooltip>
        </div>
        <div class="edit-field">
            <label for="create-desc-input">Description</label>
            <Tooltip text="Optional notes describing this collection" position="bottom">
                <textarea
                        id="create-desc-input"
                        bind:value={description}
                        placeholder="Description (optional)"
                        rows="3"
                ></textarea>
            </Tooltip>
        </div>
    </div>
    {#snippet footer()}
        <Tooltip text="Discard and close">
            <Button variant="secondary" onclick={onClose}>Cancel</Button>
        </Tooltip>
        <Tooltip text={name.trim() ? "Create this collection" : "Enter a collection name first"}>
            <Button variant="primary" onclick={createCollection} disabled={loading || !name.trim()}>Create</Button>
        </Tooltip>
    {/snippet}
</Modal>

<style>
    .form-body {
        padding: 20px 24px;
        display: flex;
        flex-direction: column;
        gap: 46px;
        width: 100%;
        box-sizing: border-box;
    }

    .error-message {
        font-size: 12px;
        color: var(--primary-danger);
        background: rgba(248, 113, 113, 0.1);
        border: 1px solid rgba(248, 113, 113, 0.3);
        padding: 8px 10px;
        border-radius: 4px;
    }

    .edit-field {
        display: flex;
        flex-direction: column;
        gap: 6px;
    }

    .edit-field label {
        font-size: var(--font-small);
        color: var(--primary-light);
        font-weight: 500;
        text-transform: uppercase;
        letter-spacing: 1px;
    }

    .edit-field input,
    .edit-field textarea {
        background: var(--background);
        border: var(--border-small) solid var(--primary-dark);
        border-radius: 7px;
        color: var(--text-color);
        padding: 8px 12px;
        font-size: var(--font-small);
        outline: none;
        transition: border-color 0.2s;
        font-family: inherit;
    }

    .edit-field input:focus,
    .edit-field textarea:focus {
        border-color: var(--primary);
    }
</style>