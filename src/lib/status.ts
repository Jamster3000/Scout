import {appStore, type AppStore} from "#lib/stores/appStore.ts";
import {formatTime} from "#lib/format.ts";

let activityTimer: ReturnType<typeof setTimeout> | undefined;

export function statusLabel(s: AppStore): string {
    if (s.indexing) return indexingLabel(s);
    if (s.activity) return s.activity;
    return s.status;
}

function indexingLabel(s: AppStore): string {
    const verb = s.reindexing ? "Re-indexing" : "Indexing";
    const base = s.indexTotal > 0
        ? `${verb} ${s.indexDone} / ${s.indexTotal}`
        : `${verb}…`;
    return s.indexEstimatedMs
        ? `${base} · about ${formatTime(s.indexEstimatedMs)} left`
        : base;
}

export function flashActivity(text: string, ms = 2000) {
    appStore.update(s => ({...s, activity: text}));
    clearTimeout(activityTimer);

    if (ms !== 0) {
        activityTimer = setTimeout(() => {
            appStore.update(s => ({...s, activity: null}));
        }, ms);
    }
}

export function clearActivity() {
    clearTimeout(activityTimer);
    appStore.update(s => ({...s, activity: null}));
}