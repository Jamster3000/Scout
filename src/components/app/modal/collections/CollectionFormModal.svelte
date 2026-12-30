<script lang="ts">
    import Button from "#components/ui/Button.svelte";
    import Input from "#components/ui/Input.svelte";
    import Modal from "#components/ui/Modal.svelte";
    import Tooltip from "#components/ui/Tooltip.svelte";
    import * as api from "#lib/api/index.ts";
    import {modals} from "#lib/stores/modalStore.ts";
    import {collectionStore, loadCollections} from "#lib/stores/collectionStore.ts";

    type CollectionForm =
        | { mode: "create" }
        | { mode: "edit"; id: number; name: string; description: string };

    const form = $derived(
        $modals.collectionForm ? (modals.getData("collectionForm") as CollectionForm | undefined) : undefined,
    );
    const isEdit = $derived(form?.mode === "edit");

    let name = $state("");
    let description = $state("");
    let loading = $state(false);
    let error = $state<string | null>(null);

    $effect(() => {
        if (!form) return;
        name = form.mode === "edit" ? form.name : "";
        description = form.mode === "edit" ? form.description : "";
        error = null;
    });

    function showError(message: string, duration = 3500) {
        error = message;
        setTimeout(() => (error = null), duration);
    }

    function close() {
        modals.close("collectionForm");
    }

    async function save() {
        const current = form;
        const trimmed = name.trim();
        if (!current || !trimmed || loading) return;

        const duplicate = $collectionStore.collections.some(
            (c) =>
                c.name.toLowerCase() === trimmed.toLowerCase() &&
                (current.mode === "create" || c.id !== current.id),
        );
        if (duplicate) {
            showError("A collection with this name already exists", 3000);
            return;
        }

        loading = true;
        try {
            if (current.mode === "create") {
                await api.createCollection(trimmed, description.trim() || null);
            } else {
                await api.renameCollection(current.id, trimmed, description.trim() || null);
            }
            await loadCollections();
            close();
        } catch (e) {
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

<Modal isOpen={$modals.collectionForm} width="480px" title={isEdit ? "Edit Collection" : "Create Collection"} onClose={close}>
    <div class="form-body">
        {#if error}
            <div class="error-message" role="alert">{error}</div>
        {/if}

        <Tooltip text={isEdit ? "Update the collection name" : "Enter a unique name for the collection"} position="bottom">
            <Input
                    id="collection-name-input"
                    label="Name"
                    placeholder="Collection name"
                    bind:value={name}
                    onkeydown={(e) => e.key === "Enter" && save()}
            />
        </Tooltip>

        <Tooltip
                text={isEdit ? "Update the optional collection description" : "Optional notes describing this collection"}
                position="bottom"
        >
            <Input
                    id="collection-desc-input"
                    label="Description"
                    placeholder="Description (optional)"
                    multiline
                    rows={3}
                    bind:value={description}
            />
        </Tooltip>
    </div>

    {#snippet footer()}
        <Tooltip text={isEdit ? "Discard changes and close" : "Discard and close"}>
            <Button variant="secondary" onclick={close}>Cancel</Button>
        </Tooltip>
        <Tooltip text={isEdit ? "Save changes to this collection" : "Create this collection"}>
            <Button variant="primary" onclick={save} disabled={loading || !name.trim()}>
                {isEdit ? "Save" : "Create"}
            </Button>
        </Tooltip>
    {/snippet}
</Modal>

<style>
    .form-body {
        padding: 20px 24px;
        display: flex;
        flex-direction: column;
        gap: 20px;
        width: 100%;
    }

    .error-message {
        font-size: var(--font-xsmall);
        color: var(--primary-danger);
        background: var(--primary-danger-tint);
        border: var(--border-small) solid var(--danger-tint);
        padding: 8px 10px;
        border-radius: 6px;
    }
</style>