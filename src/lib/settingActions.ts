import * as api from "#lib/api/index.ts";

export const settingActions: Record<string, (value: string) => Promise<void>> = {
    regenerate_thumbnails: async (value) => {
        await api.regenerateThumbnails(Number(value));
    },
};
