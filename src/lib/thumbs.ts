const cache = new Map<string, string>();

export function thumbUrl(path: string, bytes: Uint8Array | null): string | null {
	const cached = cache.get(path);
	if (cached) return cached;
	if (!bytes || bytes.length === 0) return null;
	const url = URL.createObjectURL(
		new Blob([new Uint8Array(bytes)], { type: "image/jpeg" })
	);
	cache.set(path, url);
	return url;
}

export function clearThumbUrls() {
	for (const url of cache.values()) URL.revokeObjectURL(url);
	cache.clear();
}