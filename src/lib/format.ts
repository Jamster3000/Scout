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