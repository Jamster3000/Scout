<script lang="ts">
	import { onMount } from "svelte";
	import { listen, type UnlistenFn } from "@tauri-apps/api/event";
	import { getCurrentWindow } from "@tauri-apps/api/window";
	import { open, confirm } from "@tauri-apps/plugin-dialog";
	import {
		isPermissionGranted,
		requestPermission,
		sendNotification,
	} from "@tauri-apps/plugin-notification";
	import * as api from "$lib/api/index";
	import { clearThumbUrls } from "$lib/thumbs";
	import type { AppSettings } from "$types/settings";
	import type { Collection } from "$types/collection";
	import type { Folder } from "$types/folder";
	import type { Model } from "$types/model";
	import type { Hit, ScoredHit } from "$types/search";
	import Header from "$src/components/app/Header.svelte";
	import Gallery from "$src/components/app/Gallery.svelte";
	import ContextMenu from "$src/components/app/ContextMenu.svelte";
	import Lightbox from "$src/components/app/Lightbox.svelte";
	import HamburgerMenu from "$src/components/app/HamburgerMenu.svelte";
	import SettingsModal from "$src/components/app/SettingsModal.svelte";
	import IndexModal from "$src/components/app/IndexModal.svelte";
	import DeleteConfirmModal from "$src/components/app/DeleteConfirmModal.svelte";
	import DuplicatesModal from "$src/components/app/DuplicatesModal.svelte";
	import ManageFoldersModal from "$src/components/app/ManageFoldersModal.svelte";
	import CollectionsModal from "$src/components/app/CollectionsModal.svelte";

	type Flash = "correct" | "incorrect" | "collection";
	type PendingDelete = { type: "db" | "system"; paths: string[] };
	type SelectedImage = {
		path: string;
		score: number;
		rawPreview: number[] | null;
	};
	type MenuState = { x: number; y: number; path: string };

	const THUMB_PAGE_SIZE = 40;
	const DEFAULT_SETTINGS: AppSettings = {
		model_family: "CLIP ViT-B-16",
		image_model: "",
		text_model: "",
		thumbnail_size: "224",
		image_layout: "grid",
		excluded_file_types: "",
		notify_on_complete: "1",
		prompt_delete_db: "1",
		prompt_delete_system: "1",
		deduplicate_mode: "db",
		auto_deduplicate: "0",
	};

	// Search and results
	let query = $state("");
	let results = $state.raw<Hit[]>([]);
	let visibleResults = $state.raw<Hit[]>([]);
	let searching = $state(false);
	let debounceTimer: ReturnType<typeof setTimeout> | undefined;
	let thumbLoadedCount = 0;
	let thumbLoading = false;

	// App status
	let status = $state("Ready");
	let count = $state(0);
	let indexing = $state(false);
	let indexDone = $state(0);
	let indexTotal = $state(0);
	let indexEstimatedMs = $state<number | null>(null);
	let isReindexing = false;
	let appDragOver = $state(false);
	let showHamburger = $state(false);
	let settings = $state<AppSettings>({ ...DEFAULT_SETTINGS });

	// Selection, feedback and deletion
	let selectedPaths = $state<Set<string>>(new Set());
	let deletingPaths = $state<Set<string>>(new Set());
	let feedbackFlash = $state<Map<string, Flash>>(new Map());
	let contextMenu = $state<MenuState | null>(null);
	let selectedImage = $state<SelectedImage | null>(null);
	let pendingDelete = $state<PendingDelete | null>(null);
	let lastClickedIndex: number | null = null;

	// Index modal
	let showIndexModal = $state(false);
	let indexMode = $state<"folder" | "file">("folder");
	let indexPath = $state("");
	let indexRecursive = $state(true);
	let autoIndex = $state(false);

	// Other modals
	let showSettingsModal = $state(false);
	let showDuplicatesModal = $state(false);
	let duplicateGroups = $state<string[][]>([]);
	let showManageFolders = $state(false);
	let managedFolders = $state<Folder[]>([]);
	let foldersLoading = $state(false);
	let showCollectionsModal = $state(false);
	let collections = $state<Collection[]>([]);
	let imageCollectionsMap = $state<Map<string, Set<number>>>(new Map());

	const plural = (n: number) => (n === 1 ? "" : "s");
	const delay = (ms: number) => new Promise((r) => setTimeout(r, ms));

	function targetPaths(): string[] {
		if (selectedPaths.size > 0) return [...selectedPaths];
		return contextMenu ? [contextMenu.path] : [];
	}

	function clearSelection() {
		selectedPaths = new Set();
		lastClickedIndex = null;
	}

	function fromMenu(action: () => void) {
		showHamburger = false;
		action();
	}

	function openIndexModal() {
		indexPath = "";
		showIndexModal = true;
	}

	function openCollections() {
		contextMenu = null;
		loadCollections();
		showCollectionsModal = true;
	}

	function openManageFolders() {
		showManageFolders = true;
		loadFolders();
	}

	function notifyEnabled() {
		return settings.notify_on_complete === "1";
	}

	async function notify(title: string, body: string) {
		let granted = await isPermissionGranted();
		if (!granted) granted = (await requestPermission()) === "granted";
		if (granted) sendNotification({ title, body });
	}

	function flashFeedback(path: string, type: Flash, ms: number) {
		feedbackFlash = new Map(feedbackFlash).set(path, type);
		setTimeout(() => {
			const next = new Map(feedbackFlash);
			next.delete(path);
			feedbackFlash = next;
		}, ms);
	}

	function dropFromResults(paths: string[]) {
		results = results.filter(([p]) => !paths.includes(p));
		visibleResults = visibleResults.filter(([p]) => !paths.includes(p));
	}

	// Settings

	async function loadSettings() {
		try {
			settings = await api.getSettings();
		} catch (e) {
			console.error("Failed to load settings:", e);
		}
	}

	async function saveSetting(key: keyof AppSettings, value: string) {
		try {
			await api.setSettings(key, value);
			settings = { ...settings, [key]: value };
		} catch (e) {
			console.error("Failed to save setting:", e);
		}
	}

	async function handleModelChange(model: Model) {
		try {
			await saveSetting("model_family", model.id);
			await saveSetting("image_model", model.image_model);
			await saveSetting("text_model", model.text_model);
			await api.reloadModel();

			results = [];
			visibleResults = [];
			selectedPaths = new Set();
			query = "";
			clearThumbUrls();

			status = `Model changed to ${model.name}`;
			if (notifyEnabled())
				await notify("Scout", `Model changed to ${model.name}`);
		} catch (e) {
			console.error("Failed to change model:", e);
			status = "Failed to change model";
		}
	}

	async function regenThumbnails() {
		showSettingsModal = false;
		status = "Regenerating thumbnails...";
		indexing = true;

		results = [];
		visibleResults = [];
		query = "";
		clearThumbUrls();

		try {
			await api.regenerateThumbnails(Number(settings.thumbnail_size));
			status = "Thumbnails regenerated";
		} catch (e) {
			status = "Failed";
			console.error(e);
		} finally {
			indexing = false;
		}
	}

	async function clearDatabase() {
		showSettingsModal = false;
		const confirmed = await confirm(
			"This will delete ALL indexed images, embeddings, thumbnails, and feedback from the database. Files on disk are not affected. This cannot be undone.",
			{ title: "Clear Database", kind: "warning" },
		);
		if (!confirmed) return;
		try {
			await api.clearDatabase();
			results = [];
			visibleResults = [];
			query = "";
			clearThumbUrls();
			await getCount();
			status = "Database cleared";
		} catch (e) {
			status = "Failed to clear database";
			console.error(e);
		}
	}

	async function runDuplicateFind() {
		showSettingsModal = false;
		status = "Finding duplicates...";
		indexing = true;
		try {
			duplicateGroups = await api.findDuplicates();
			if (duplicateGroups.length === 0) {
				status = "No duplicates found";
			} else {
				showDuplicatesModal = true;
				status = `Found ${duplicateGroups.length} duplicate groups`;
			}
		} catch (e) {
			status = "Failed to find duplicates";
			console.error(e);
		} finally {
			indexing = false;
		}
	}

	async function runRemoveDuplicates() {
		try {
			const removed = await api.removeDuplicates(
				settings.deduplicate_mode,
			);
			showDuplicatesModal = false;
			await getCount();
			status = `Removed ${removed} duplicate${plural(removed)}`;
		} catch (e) {
			console.error(e);
		}
	}

	// Search

	function scheduleSearch() {
		clearTimeout(debounceTimer);
		debounceTimer = setTimeout(search, 400);
	}

	async function search() {
		if (!query.trim()) {
			results = [];
			visibleResults = [];
			status = "Ready";
			return;
		}

		searching = true;
		status = "Searching...";
		try {
			const ranked = await api.search(query);
			await showResults(ranked, `${ranked.length} results`);
			await loadCollections();
		} catch (e) {
			status = "Search failed";
			console.error(e);
		}
		searching = false;
	}

	async function findSimilar(path: string) {
		contextMenu = null;
		searching = true;
		status = "Finding similar...";
		try {
			const ranked = await api.findSimilar(path);
			await showResults(ranked, `${ranked.length} similar images`);
			query = "";
		} catch (e) {
			status = "Failed";
			console.error(e);
		}
		searching = false;
	}

	async function refreshResults() {
		if (query.trim()) {
			await search();
		} else {
			results = [];
			visibleResults = [];
		}
	}

	async function showResults(ranked: ScoredHit[], message: string) {
		clearThumbUrls();
		results = ranked.map(
			([path, score, ratio]): Hit => [path, score, ratio, null, null],
		);
		thumbLoadedCount = 0;
		visibleResults = results.slice(0, THUMB_PAGE_SIZE);
		status = message;
		await loadNextThumbnailPage();
	}

	async function loadNextThumbnailPage() {
		if (thumbLoading || thumbLoadedCount >= results.length) return;
		thumbLoading = true;

		const paths = results
			.slice(thumbLoadedCount, thumbLoadedCount + THUMB_PAGE_SIZE)
			.map(([p]) => p);

		try {
			const fetched = await api.getThumbnails(paths);

			const byPath = new Map<
				string,
				{ thumb: number[] | null; raw: number[] | null }
			>();
			for (const [p, thumb, raw] of fetched) {
				byPath.set(p, { thumb, raw });
			}

			results = results.map((hit): Hit => {
				const got = byPath.get(hit[0]);
				return got ? [hit[0], hit[1], hit[2], got.thumb, got.raw] : hit;
			});
			thumbLoadedCount += paths.length;
			visibleResults = results.slice(0, thumbLoadedCount);
		} catch (e) {
			console.error("Failed to load thumbnails:", e);
		}
		thumbLoading = false;
	}

	function handleGalleryScroll(e: Event) {
		const el = e.currentTarget as HTMLElement;
		const nearBottom =
			el.scrollHeight - el.scrollTop - el.clientHeight < 400;
		if (nearBottom) loadNextThumbnailPage();
	}

	// Card selection

	function handleCardClick(
		e: MouseEvent,
		path: string,
		index: number,
		rawPreview: number[] | null,
	) {
		if (e.ctrlKey || e.metaKey) {
			const next = new Set(selectedPaths);
			if (next.has(path)) next.delete(path);
			else next.add(path);
			selectedPaths = next;
			lastClickedIndex = index;
		} else if (e.shiftKey && lastClickedIndex !== null) {
			selectRange(lastClickedIndex, index);
		} else {
			selectedPaths = new Set([path]);
			lastClickedIndex = index;
			selectedImage = { path, score: results[index][1], rawPreview };
		}
	}

	function selectRange(from: number, to: number) {
		const start = Math.min(from, to);
		const end = Math.max(from, to);
		const total = end - start;
		const duration = Math.min(600, Math.max(200, total * 40));
		const delayPerCard = total > 0 ? duration / total : 0;

		for (let i = start; i <= end; i++) {
			setTimeout(
				() => {
					selectedPaths = new Set([...selectedPaths, results[i][0]]);
				},
				(i - start) * delayPerCard,
			);
		}
	}

	function openCardMenu(e: MouseEvent, path: string, index: number) {
		e.preventDefault();
		e.stopPropagation();
		if (!selectedPaths.has(path)) {
			selectedPaths = new Set([path]);
			lastClickedIndex = index;
		}
		const menuW = 210;
		const menuH = selectedPaths.size > 1 ? 180 : 320;
		contextMenu = {
			x:
				e.clientX + menuW > window.innerWidth
					? e.clientX - menuW
					: e.clientX,
			y:
				e.clientY + menuH > window.innerHeight
					? e.clientY - menuH
					: e.clientY,
			path,
		};
	}

	// Context menu actions

	async function openImage(path: string) {
		contextMenu = null;
		try {
			await api.openPath(path);
		} catch (e) {
			console.error(e);
		}
	}

	async function showInFolder(path: string) {
		contextMenu = null;
		try {
			await api.showInFolder(path);
		} catch (e) {
			console.error(e);
		}
	}

	async function copyPath(path: string) {
		contextMenu = null;
		await navigator.clipboard.writeText(path);
	}

	async function markFeedback(signal: 1 | -1) {
		const paths = targetPaths();
		contextMenu = null;
		try {
			for (const path of paths) {
				await api.markFeedback(path, signal);
				flashFeedback(
					path,
					signal === 1 ? "correct" : "incorrect",
					2500,
				);
			}
			if (signal === -1) {
				deletingPaths = new Set(paths);
				await delay(500);
				dropFromResults(paths);
				clearSelection();
				deletingPaths = new Set();
				status = `${results.length} results`;
			}
		} catch (e) {
			console.error(e);
		}
	}

	function deleteSelected(type: "db" | "system") {
		const paths = targetPaths();
		contextMenu = null;
		if (paths.length === 0) return;

		const shouldPrompt =
			type === "system"
				? settings.prompt_delete_system === "1"
				: settings.prompt_delete_db === "1";

		if (shouldPrompt) pendingDelete = { type, paths };
		else removePaths(type, paths);
	}

	function confirmDelete() {
		if (!pendingDelete) return;
		const { type, paths } = pendingDelete;
		pendingDelete = null;
		removePaths(type, paths);
	}

	function cancelDelete() {
		pendingDelete = null;
	}

	async function removePaths(type: "db" | "system", paths: string[]) {
		deletingPaths = new Set(paths);
		await delay(500);
		try {
			for (const path of paths) {
				if (type === "db") await api.deleteFromDb(path);
				else await api.deleteFromSystem(path);
			}
			dropFromResults(paths);
			clearSelection();
			await getCount();
			status = type === "db" ? "Removed from index" : "File deleted";
		} catch (e) {
			console.error(e);
		}
		deletingPaths = new Set();
	}

	// Collections

	async function loadCollections() {
		try {
			collections = await api.getCollections();
			const missing = visibleResults
				.map(([p]) => p)
				.filter((p) => !imageCollectionsMap.has(p));
			await loadImageCollections(missing);
		} catch (e) {
			console.error("Failed to load collections:", e);
		}
	}

	async function loadImageCollections(paths: string[]) {
		const next = new Map(imageCollectionsMap);
		for (const path of paths) {
			try {
				const cols = await api.getImageCollections(path);
				next.set(path, new Set(cols.map((c) => c.id)));
			} catch (e) {
				console.error(`Failed to load collections for ${path}:`, e);
			}
		}
		imageCollectionsMap = next;
	}

	function setImageCollection(
		path: string,
		collectionId: number,
		present: boolean,
	) {
		const set = new Set(imageCollectionsMap.get(path));
		if (present) set.add(collectionId);
		else set.delete(collectionId);
		imageCollectionsMap = new Map(imageCollectionsMap).set(path, set);
	}

	async function addToCollection(collectionId: number) {
		const paths = targetPaths();
		contextMenu = null;
		if (paths.length === 0) return;

		try {
			for (const path of paths) {
				await api.addToCollection(collectionId, path);
				setImageCollection(path, collectionId, true);
				flashFeedback(path, "collection", 1000);
			}
			status = `Added ${paths.length} image${plural(paths.length)} to collection`;
		} catch (e) {
			console.error("Failed to add to collection:", e);
			status = "Failed to add to collection";
		}
	}

	async function removeFromCollection(collectionId: number) {
		const path = contextMenu?.path;
		contextMenu = null;
		if (!path) return;

		try {
			await api.removeFromCollection(collectionId, path);
			setImageCollection(path, collectionId, false);
			status = "Removed from collection";
		} catch (e) {
			console.error("Failed to remove from collection:", e);
			status = "Failed to remove from collection";
		}
	}

	function addCurrentImageToCollection() {
		if (!selectedImage) return;
		const { path } = selectedImage;
		selectedPaths = new Set([path]);
		contextMenu = {
			x: window.innerWidth / 2,
			y: window.innerHeight / 2,
			path,
		};
	}

	// Folders

	async function loadFolders() {
		foldersLoading = true;
		try {
			managedFolders = await api.getWatchedFolders();
		} catch (e) {
			console.error("Failed to load folders:", e);
		}
		foldersLoading = false;
	}

	async function toggleFolderAutoIndex(path: string, enabled: boolean) {
		try {
			await api.setFolderAutoIndex(path, enabled);
			managedFolders = managedFolders.map((f) =>
				f.path === path ? { ...f, auto_index: enabled } : f,
			);
		} catch (e) {
			console.error(e);
		}
	}

	async function removeFolder(path: string, action: "unindex" | "delete") {
		try {
			const removed =
				action === "delete"
					? await api.deleteFolderFromSystem(path)
					: await api.unindexFolder(path);
			managedFolders = managedFolders.filter((f) => f.path !== path);
			await getCount();
			await refreshResults();
			status =
				action === "delete"
					? `Deleted ${removed} file${plural(removed)} from disk`
					: `Removed ${removed} image${plural(removed)} from index`;
		} catch (e) {
			console.error(e);
			status = "Failed to remove folder";
		}
	}

	// Indexing

	async function pickPath() {
		try {
			const selected = await open({
				directory: indexMode === "folder",
				multiple: false,
				title:
					indexMode === "folder" ? "Select Folder" : "Select Image",
			});
			if (typeof selected === "string") indexPath = selected;
		} catch (e) {
			console.error("Dialog failed:", e);
		}
	}

	async function startIndexing() {
		if (!indexPath.trim()) return;
		const path = indexPath;

		showIndexModal = false;
		indexing = true;
		indexDone = 0;
		indexTotal = 0;
		status = "Indexing...";

		try {
			if (indexMode === "folder") await api.saveFolder(path, autoIndex);
			await api.indexDirectory(path, notifyEnabled());
			await getCount();
			status = "Indexing complete";
		} catch (e) {
			status = "Indexing failed";
			console.error(e);
		} finally {
			indexing = false;
			indexPath = "";
		}
	}

	async function getCount() {
		try {
			count = await api.getIndexedCount();
		} catch (e) {
			console.error("Failed to get count:", e);
		}
	}

	// Window and keyboard

	function addCurrentImageToCollectionFromKey() {}

	function handleKeydown(e: KeyboardEvent) {
		const inTextField =
			e.target instanceof HTMLInputElement ||
			e.target instanceof HTMLTextAreaElement;

		if ((e.ctrlKey || e.metaKey) && e.key === "a" && !inTextField) {
			e.preventDefault();
			selectedPaths = new Set(visibleResults.map(([p]) => p));
			return;
		}

		if (e.key !== "Escape") return;
		if (pendingDelete) {
			pendingDelete = null;
			return;
		}
		selectedImage = null;
		showIndexModal = false;
		showSettingsModal = false;
		contextMenu = null;
	}

	function handleWindowClick(e: MouseEvent) {
		contextMenu = null;
		showHamburger = false;
		if (!(e.target as Element).closest(".card")) clearSelection();
	}

	onMount(() => {
		const unlisteners: Promise<UnlistenFn>[] = [
			listen<{ paths: string[] }>("tauri://drag-drop", (event) => {
				appDragOver = false;
				const path = event.payload.paths[0];
				if (!path) return;
				const hasExtension = path.includes(".") && !/[\\/]$/.test(path);
				indexPath = path;
				indexMode = hasExtension ? "file" : "folder";
				showIndexModal = true;
			}),
			listen("tauri://drag-enter", () => {
				appDragOver = true;
			}),
			listen("tauri://drag-leave", () => {
				appDragOver = false;
			}),
			listen<number>("reindex-started", (event) => {
				indexing = true;
				isReindexing = true;
				indexDone = 0;
				indexTotal = event.payload;
			}),
			listen("index-complete", async () => {
				indexing = false;
				isReindexing = false;
				await getCount();
				status = "Indexing complete";
				if (notifyEnabled()) await notify("Scout", "Indexing complete");
			}),
			listen<number>("duplicates-removed", async (event) => {
				await getCount();
				status = `Auto-removed ${event.payload} duplicate${plural(event.payload)}`;
			}),
			listen("close-requested-while-indexing", async () => {
				const confirmed = await confirm(
					"Indexing is currently in progress. Are you sure you want to close?",
					{ title: "Scout", kind: "warning" },
				);
				if (confirmed) await getCurrentWindow().close();
			}),
			listen<{
				done: number;
				total: number;
				estimated_remaining_ms: number | null;
			}>("index-progress", (event) => {
				indexDone = event.payload.done;
				indexTotal = event.payload.total;
				indexEstimatedMs = event.payload.estimated_remaining_ms;
				status = `${isReindexing ? "Re-indexing" : "Indexing"} ${indexDone} / ${indexTotal}`;
			}),
		];

		loadSettings();
		getCount();
		loadCollections();

		return () => {
			for (const unlisten of unlisteners) unlisten.then((fn) => fn());
		};
	});
</script>

<svelte:window onkeydown={handleKeydown} onclick={handleWindowClick} />

<div class="app">
	{#if appDragOver}
		<div class="app-drop-overlay" role="status" aria-live="polite">
			<div class="app-drop-inner">
				<svg
					width="48"
					height="48"
					viewBox="0 0 24 24"
					fill="none"
					stroke="currentColor"
					stroke-width="1.5"
					><path
						d="M21 15v4a2 2 0 01-2 2H5a2 2 0 01-2-2v-4"
					/><polyline points="17 8 12 3 7 8" /><line
						x1="12"
						y1="3"
						x2="12"
						y2="15"
					/></svg
				>
				<span>Drop to index</span>
			</div>
		</div>
	{/if}

	<Header
		{status}
		{count}
		{indexing}
		{indexDone}
		{indexTotal}
		{indexEstimatedMs}
		{searching}
		{query}
		{showHamburger}
		onIndexClick={openIndexModal}
		onSettingsClick={() => (showSettingsModal = true)}
		onQueryInput={(e) => {
			query = (e.target as HTMLInputElement).value;
			scheduleSearch();
		}}
		onHamburgerToggle={() => (showHamburger = !showHamburger)}
		onManageFoldersClick={openManageFolders}
		onCollectionsClick={openCollections}
	/>

	{#if showHamburger}
		<HamburgerMenu
			{indexing}
			onClose={() => (showHamburger = false)}
			onIndexClick={() => fromMenu(openIndexModal)}
			onSettingsClick={() => fromMenu(() => (showSettingsModal = true))}
			onManageFoldersClick={() => fromMenu(openManageFolders)}
			onCollectionsClick={() => fromMenu(openCollections)}
		/>
	{/if}

	<Gallery
		results={visibleResults}
		{count}
		{selectedPaths}
		{feedbackFlash}
		{deletingPaths}
		contextMenuPath={contextMenu?.path}
		layout={settings.image_layout === "masonry" ? "masonry" : "grid"}
		onCardClick={handleCardClick}
		onCardRightClick={(e, path, _score, index) =>
			openCardMenu(e, path, index)}
		onGridClick={clearSelection}
		onScroll={handleGalleryScroll}
	/>

	{#if contextMenu}
		{@const menu = contextMenu}
		<ContextMenu
			x={menu.x}
			y={menu.y}
			{selectedPaths}
			contextMenuPath={menu.path}
			{collections}
			{imageCollectionsMap}
			onOpen={() => openImage(menu.path)}
			onShowInFolder={() => showInFolder(menu.path)}
			onFindSimilar={() => findSimilar(menu.path)}
			onCopyPath={() => copyPath(menu.path)}
			onAddToCollection={addToCollection}
			onRemoveFromCollection={removeFromCollection}
			onOpenCollectionsModal={openCollections}
			onMarkCorrect={() => markFeedback(1)}
			onMarkIncorrect={() => markFeedback(-1)}
			onDeleteFromDb={() => deleteSelected("db")}
			onDeleteFromSystem={() => deleteSelected("system")}
		/>
	{/if}

	{#if pendingDelete}
		<DeleteConfirmModal
			deleteType={pendingDelete.type}
			pendingDeletePath={pendingDelete.paths[0]}
			pendingDeletePaths={pendingDelete.paths}
			onConfirm={confirmDelete}
			onCancel={cancelDelete}
		/>
	{/if}

	{#if showIndexModal}
		<IndexModal
			{indexMode}
			{indexPath}
			{indexRecursive}
			{autoIndex}
			onIndexModeChange={(mode: "folder" | "file") => (indexMode = mode)}
			onPickPath={pickPath}
			onRecursiveChange={(val: boolean) => (indexRecursive = val)}
			onAutoIndexChange={(val: boolean) => (autoIndex = val)}
			onStartIndexing={startIndexing}
			onClose={() => (showIndexModal = false)}
		/>
	{/if}

	{#if showSettingsModal}
		<SettingsModal
			{settings}
			onSave={saveSetting}
			onModelChange={handleModelChange}
			onRegenThumbnails={regenThumbnails}
			onDuplicateFind={runDuplicateFind}
			onClearDatabase={clearDatabase}
			onClose={() => (showSettingsModal = false)}
		/>
	{/if}

	{#if showDuplicatesModal}
		<DuplicatesModal
			{duplicateGroups}
			{settings}
			onRemove={runRemoveDuplicates}
			onClose={() => (showDuplicatesModal = false)}
		/>
	{/if}

	{#if selectedImage}
		<Lightbox
			imagePath={selectedImage.path}
			score={selectedImage.score}
			rawPreview={selectedImage.rawPreview}
			onClose={() => (selectedImage = null)}
			onAddToCollection={addCurrentImageToCollection}
		/>
	{/if}

	{#if showManageFolders}
		<ManageFoldersModal
			folders={managedFolders}
			loading={foldersLoading}
			onToggleAutoIndex={toggleFolderAutoIndex}
			onUnindexFolder={(path) => removeFolder(path, "unindex")}
			onDeleteFromSystem={(path) => removeFolder(path, "delete")}
			onAddFolder={() => {
				showManageFolders = false;
				openIndexModal();
			}}
			onClose={() => (showManageFolders = false)}
		/>
	{/if}

	{#if showCollectionsModal}
		<CollectionsModal
			bind:showModal={showCollectionsModal}
			bind:collections
		/>
	{/if}
</div>

<style>
	.app {
		display: flex;
		flex-direction: column;
		height: 100vh;
		background: var(--background);
		position: relative;
	}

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
		font-family: var(--secondary-font);
		font-size: var(--font-large);
		letter-spacing: 2px;
	}
</style>
