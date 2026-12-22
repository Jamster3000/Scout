import {invoke} from "@tauri-apps/api/core";

export type ThumbFrame = [string, Uint8Array | null, Uint8Array | null];

export async function getThumbnails(paths: string[]): Promise<ThumbFrame[]> {
    const raw = await invoke<ArrayBuffer | Uint8Array>("get_thumbnails", {paths});

    const bytes = raw instanceof Uint8Array ? raw : new Uint8Array(raw);
    const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);

    const frames: ThumbFrame[] = [];
    let offset = 0;
    for (const path of paths) {
        const thumbLen = view.getUint32(offset, true);
        const rawLen = view.getUint32(offset + 4, true);

        offset += 8;

        const thumb = thumbLen > 0 ? bytes.subarray(offset, offset + thumbLen) : null;

        offset += thumbLen;

        const preview = rawLen > 0 ? bytes.subarray(offset, offset + rawLen) : null;

        offset += rawLen;
        frames.push([path, thumb, preview]);
    }
    return frames;
}


export async function regenerateThumbnails(size: number): Promise<void> {
    await invoke("regenerate_thumbnails", {size});
}