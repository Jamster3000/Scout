<script lang="ts">
    import {getVersion} from "@tauri-apps/api/app";
    import {openUrl} from "@tauri-apps/plugin-opener";

    const GITHUB_URL = "https://github.com/Jamster3000/Scout";
    const LICENSE_URL = "https://github.com/Jamster3000/Scout/blob/main/LICENSE";

    let version = $state("Unknown");

    $effect(() => {
        getVersion()
            .then((v) => (version = v))
            .catch((e) => console.error("Failed to read app version:", e));
    });

    function open(url: string) {
        openUrl(url).catch((e) => console.error("Failed to open link:", e));
    }
</script>

<section class="panel">
    <h3 class="panel-title">About</h3>

    <div class="panel-group">
        <div class="row">
            <div class="text">
                <span class="label">Version</span>
                <span class="hint">The version of Scout you are running.</span>
            </div>
            <span class="value">{version}</span>
        </div>

        <div class="row">
            <div class="text">
                <span class="label">Source code</span>
                <span class="hint">Scout is open source on GitHub.</span>
            </div>
            <button type="button" class="link" onclick={() => open(GITHUB_URL)}>GitHub</button>
        </div>

        <div class="row">
            <div class="text">
                <span class="label">License</span>
                <span class="hint">Apache License, Version 2.0 (January 2004).</span>
            </div>
            <button type="button" class="link" onclick={() => open(LICENSE_URL)}>View license</button>
        </div>
    </div>
</section>

<style>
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
        letter-spacing: 1px;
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

    .row + .row {
        border-top: var(--border-small) solid var(--primary-dark);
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

    .value {
        font-size: var(--font-large);
        font-family: var(--secondary-font);
        color: var(--primary-light);
    }

    .link {
        background: none;
        border: none;
        padding: 0;
        font-size: var(--font-small);
        color: var(--primary);
        cursor: pointer;
        text-decoration: underline;
        flex-shrink: 0;
    }

    .link:hover,
    .link:focus {
        outline: none;
        color: var(--primary-light);
    }
</style>