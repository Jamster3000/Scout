<script lang="ts">
    import * as api from "$lib/api/index";
    import {modals} from "$modalStore";
    import Button from "$components/ui/Button.svelte";
    import Modal from "$components/ui/Modal.svelte";

    type ConfirmData = {
        type?: "db" | "system";
        paths?: string[];
        title?: string;
        message?: string;
        confirmText?: string;
        confirmVariant?: "primary" | "secondary" | "danger";
        onConfirm?: () => void | Promise<void>;
        onClose?: () => void;
    };

    let isOpen = $derived($modals.confirmation);
    let data = $derived(
        isOpen ? (modals.getData("confirmation") as ConfirmData | undefined) : undefined,
    );

    let paths = $derived(data?.paths ?? []);
    let isDelete = $derived(
        paths.length > 0 && (data?.type === "db" || data?.type === "system"),
    );

    let title = $derived(
        data?.title ??
        (isDelete
            ? data?.type === "system"
                ? "Delete from system"
                : "Delete from database"
            : "Confirm"),
    );
    let confirmText = $derived(
        data?.confirmText ??
        (isDelete
            ? data?.type === "system"
                ? "Delete file"
                : "Remove from index"
            : "Confirm"),
    );
    let confirmVariant = $derived(
        data?.confirmVariant ?? (isDelete ? "danger" : "primary"),
    );

    let busy = $state(false);

    function close() {
        if (busy) return;
        const onClose = data?.onClose;
        modals.close("confirmation");
        onClose?.();
    }

    async function confirm() {
        if (busy) return;
        busy = true;
        try {
            if (isDelete && data?.type) {
                for (const path of paths) {
                    if (data.type === "db") await api.deleteFromDb(path);
                    else await api.deleteFromSystem(path);
                }
            }
            await data?.onConfirm?.();
            modals.close("confirmation");
        } catch (e) {
            console.error("Confirmation action failed:", e);
        } finally {
            busy = false;
        }
    }
</script>

<Modal {isOpen} width="420px" {title} onClose={close}>
    <div class="confirm-desc">
        {#if isDelete}
            <p class="delete-copy">
                {#if data?.type === "system"}
                    This will permanently delete the file from your storage. This cannot be undone.
                {:else}
                    This will remove the image from Scout's index. The file will remain on your system.
                {/if}
            </p>
            <p class="delete-path">
                {paths.length > 1 ? `${paths.length} files selected` : paths[0]}
            </p>
        {:else}
            <p class="delete-copy">{data?.message ?? "Are you sure you want to continue?"}</p>
        {/if}
    </div>

    {#snippet footer()}
        <Button variant="secondary" onclick={close} disabled={busy}>Cancel</Button>
        <Button variant={confirmVariant} onclick={confirm} disabled={busy}>
            {busy ? "Working..." : confirmText}
        </Button>
    {/snippet}
</Modal>

<style>
    .confirm-desc {
        font-size: var(--font-small);
        color: var(--primary-very-light);
        line-height: 1.6;
        margin: 0;
        padding: 0 4px;
        text-align: center;
        width: 100%;
        box-sizing: border-box;
    }

    .confirm-desc :global(strong) {
        color: var(--text-color);
    }

    .delete-copy {
        margin: 0 0 10px;
        font-size: 13px;
        color: var(--primary-very-light);
    }

    .delete-path {
        margin: 0;
        font-size: var(--font-xsmall);
        color: var(--primary-light);
        padding: 8px 12px;
        background: var(--background);
        border-radius: 6px;
        border: var(--border-small) solid var(--primary-dark);
        word-break: break-all;
    }
</style>