<script lang="ts">
    import {onMount} from "svelte";
    import {listen, type UnlistenFn} from "@tauri-apps/api/event";
    import {IconUpload} from "@tabler/icons-svelte-runes";
    import {appStore} from "#lib/stores/appStore.ts";
    import {modals} from "#lib/stores/modalStore.ts"

    onMount(() => {
        const listeners: Promise<UnlistenFn>[] = [
            listen<{ paths: string[] }>("tauri://drag-drop", (event) => {
                appStore.update((s) => ({ ...s, appDragOver: false }));
                const path = event.payload.paths[0];
                if (!path) return;
                const hasExtension = path.includes(".") && !/[\\/]$/.test(path);
                modals.open("index", {
                    mode: hasExtension ? "file" : "folder",
                    path,
                });
            }),
            listen("tauri://drag-enter", () => {
                appStore.update((s) => ({ ...s, appDragOver: true }));
            }),
            listen("tauri://drag-leave", () => {
                appStore.update((s) => ({ ...s, appDragOver: false }));
            }),
        ];

        return () => {
            for (const listen of listeners) {
                listen.then((fn) => fn());
            }
        };
    });
</script>

{#if $appStore.appDragOver}
    <div class="app-drop-overlay" role="status" aria-live="polite">
        <div class="app-drop-inner">
            <IconUpload size={48} />
            <span>Drop to index</span>
        </div>
    </div>
{/if}

<style>
    .app-drop-overlay {
        position: fixed;
        inset: 0;
        background: var(--background-transparent);
        border: var(--border-medium) dashed var(--primary);
        z-index: 200;
        display: flex;
        align-items: center;
        justify-content: center;
        pointer-events: none;
    }

    .app-drop-inner {
        display: flex;
        flex-direction: column;
        align-items: center;
        gap: 12px;
        color: var(--primary);
        font-family: var(--secondary-font), serif;
        font-size: var(--font-large);
        letter-spacing: 2px;
    }
</style>