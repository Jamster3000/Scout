<script lang="ts">
    let { large = false }: { large?: boolean } = $props();
</script>

<div class={['radar-spinner', { large }]} role="status" aria-label="Loading">
    {#if large}
        <div class="ring r1"></div>
        <div class="ring r2"></div>
        <div class="ring r3"></div>
    {:else}
        <div class="ring r1"></div>
        <div class="ring r2"></div>
    {/if}
    <div class="sweep"></div>
    <div class="dot"></div>
</div>

<style>
    .radar-spinner {
        position: relative;
        width: 16px;
        height: 16px;
        flex-shrink: 0;
    }

    .radar-spinner.large {
        width: 140px;
        height: 140px;
    }

    .ring {
        position: absolute;
        border-radius: 50%;
        top: 50%;
        left: 50%;
        transform: translate(-50%, -50%);
        border: var(--border-small) solid rgba(124, 58, 237, 0.5);
    }

    /* Small (Header) variants */
    .radar-spinner:not(.large) .r1 {
        width: 16px;
        height: 16px;
    }
    .radar-spinner:not(.large) .r2 {
        width: 9px;
        height: 9px;
        border-color: rgba(124, 58, 237, 0.8);
    }
    .radar-spinner:not(.large) .sweep {
        width: 8px;
        height: 1px;
        animation: sweep 1.5s linear infinite;
    }
    .radar-spinner:not(.large) .dot {
        width: 3px;
        height: 3px;
        box-shadow: 0 0 4px var(--primary);
    }

    /* Large (Gallery Empty State) variants */
    .radar-spinner.large .r1 {
        width: 140px;
        height: 140px;
        border-color: rgba(124, 58, 237, 0.25);
    }
    .radar-spinner.large .r2 {
        width: 95px;
        height: 95px;
        border-color: rgba(124, 58, 237, 0.45);
    }
    .radar-spinner.large .r3 {
        width: 50px;
        height: 50px;
        border-color: rgba(124, 58, 237, 0.65);
    }
    .radar-spinner.large .sweep {
        width: 70px;
        height: 2px;
        animation: sweep 3s linear infinite;
    }
    .radar-spinner.large .dot {
        width: 6px;
        height: 6px;
        box-shadow: 0 0 8px var(--primary);
    }

    .sweep {
        position: absolute;
        top: 50%;
        left: 50%;
        transform-origin: left center;
        background: linear-gradient(90deg, rgba(124, 58, 237, 1), transparent);
    }

    .dot {
        position: absolute;
        background: var(--primary);
        border-radius: 50%;
        top: 50%;
        left: 50%;
        transform: translate(-50%, -50%);
    }

    @keyframes sweep {
        from { transform: rotate(0deg); }
        to { transform: rotate(360deg); }
    }
</style>
