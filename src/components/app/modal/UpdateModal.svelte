<script lang="ts">
    import type {Update} from "@tauri-apps/plugin-updater";
    import {relaunch} from "@tauri-apps/plugin-process";
    import {modals} from "#lib/stores/modalStore.ts";
    import {dismissUpdate} from "#lib/updater.ts";
    import Button from "#components/ui/Button.svelte";
    import Modal from "#components/ui/Modal.svelte";

    let isOpen = $derived($modals.update);
    let update = $derived(
        isOpen
            ? (modals.getData("update") as {update: Update} | undefined)?.update
            : undefined,
    );

    let busy = $state(false);
    let progress = $state<number | null>(null);
    let downloaded = 0;
    let total = 0;

    function later() {
        if (busy) return;
        if (update) dismissUpdate(update.version);
        modals.close("update");
    }

    $effect(() =>
        modals.onEscape("update", () => {
            if (busy) return true;
            if (update) dismissUpdate(update.version);
            return false;
        }),
    );

    async function install() {
        if (!update || busy) return;
        busy = true;
        try {
            await update.downloadAndInstall((event) => {
                if (event.event === "Started") {
                    downloaded = 0;
                    total = event.data.contentLength ?? 0;
                } else if (event.event === "Progress") {
                    downloaded += event.data.chunkLength;
                    progress = total ? Math.round((downloaded / total) * 100) : null;
                }
            });
            await relaunch();
        } catch (e) {
            console.error("Update install failed:", e);
            busy = false;
            progress = null;
        }
    }
</script>

<Modal {isOpen} width="420px" title="Update available" onClose={later}>
    <div class="update-body">
        <p class="version">Scout {update?.version} is ready to install.</p>
        {#if update?.body}
            <p class="notes">{update.body}</p>
        {/if}
        {#if busy}
            <p class="status">
                {progress !== null ? `Downloading… ${progress}%` : "Installing…"}
            </p>
        {/if}
    </div>

    {#snippet footer()}
        <Button variant="secondary" onclick={later} disabled={busy}>Later</Button>
        <Button variant="primary" onclick={install} disabled={busy}>
            {busy ? "Installing..." : "Update now"}
        </Button>
    {/snippet}
</Modal>

<style>
    .update-body {
        display: flex;
        flex-direction: column;
        gap: 10px;
        text-align: center;
        font-size: var(--font-small);
        color: var(--primary-very-light);
    }
    .version {
        margin: 0;
        color: var(--text-color);
    }
    .notes {
        margin: 0;
        white-space: pre-wrap;
        text-align: left;
        max-height: 200px;
        overflow-y: auto;
        padding: 8px 12px;
        background: var(--background);
        border-radius: 6px;
        border: var(--border-small) solid var(--primary-dark);
    }
    .status {
        margin: 0;
        color: var(--primary-light);
    }
</style>