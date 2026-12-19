export function formatTime(ms: number | null): string {
	if (ms === null) return "";
	if (ms < 1000) return `${Math.round(ms / 100) * 100}ms`;
	if (ms < 60000) return `${Math.round(ms / 1000)}s`;
	if (ms < 3600000) {
		const m = Math.floor(ms / 60000);
		const s = Math.round((ms % 60000) / 1000);
		return s > 0 ? `${m}m ${s}s` : `${m}m`;
	}
	const h = Math.floor(ms / 3600000);
	const m = Math.round((ms % 3600000) / 60000);
	return m > 0 ? `${h}h ${m}m` : `${h}h`;
}

export function plural(n: number, word: string): string {
	return n === 1 ? word : `${word}s`;
}

export function basename(path: string): string {
	return path.replace(/\\/g, "/").split("/").pop() || path;
}

export function formatDate(unix: number | null): string {
	if (!unix) return "Never";
	return new Date(unix * 1000).toLocaleDateString(undefined, {
		year: "numeric",
		month: "short",
		day: "numeric",
		hour: "2-digit",
		minute: "2-digit",
	});
}
