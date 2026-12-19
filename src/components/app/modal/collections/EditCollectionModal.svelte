<script lang="ts">
    import Button from "$components/ui/Button.svelte";
    import Modal from "$components/ui/Modal.svelte";
    import Tooltip from "$components/ui/Tooltip.svelte";

    let {
        isOpen = false,
        initialName = "",
        initialDescription = "",
        onSave,
        onClose
    }: {
        isOpen: boolean;
        initialName: string;
        initialDescription: string;
        onSave: (name: string, description: string) => void;
        onClose: () => void;
    } = $props();

    let name = $state(initialName);
    let description = $state(initialDescription);

    // Sync local state when modal opens
    $effect(() => {
        if (isOpen) {
            name = initialName;
            description = initialDescription;
        }
    });
</script>

<Modal {isOpen} width="480px" title="Edit Collection" onClose={onClose}>
    <div class="edit-body">
        <div class="edit-field">
            <label for="edit-name-input">Name</label>
            <Tooltip text="Update the collection name" position="bottom">
                <input
                        id="edit-name-input"
                        type="text"
                        bind:value={name}
                        placeholder="Collection name"
                />
            </Tooltip>
        </div>
        <div class="edit-field">
            <label for="edit-desc-input">Description</label>
            <Tooltip text="Update the optional collection description" position="bottom">
                <textarea
                        id="edit-desc-input"
                        bind:value={description}
                        placeholder="Description (optional)"
                        rows="3"
                ></textarea>
            </Tooltip>
        </div>
    </div>
    {#snippet footer()}
        <Tooltip text="Discard changes and close">
            <Button variant="primary" onclick={onClose}>Cancel</Button>
        </Tooltip>
        <Tooltip text="Save changes to this collection">
            <Button variant="secondary" onclick={() => onSave(name, description)}>Save</Button>
        </Tooltip>
    {/snippet}
</Modal>

<style>
    .edit-body {
        padding: 20px 24px;
        display: flex;
        flex-direction: column;
        gap: 16px;
        width: 100%;
        box-sizing: border-box;
    }

    .edit-field {
        display: flex;
        flex-direction: column;
        gap: 6px;
    }

    .edit-field label {
        font-size: 12px;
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