import {writable} from 'svelte/store';

export type ModalType =
	| 'collection'
	| 'collectionForm'
	| 'confirmation'
	| 'duplicates'
	| 'index'
	| 'manageFolders'
	| 'settings'
	| 'update'
	| 'modelManager';

type ModalStore = Record<ModalType, boolean>;
type ModalData = Record<string, unknown>;

type EscapeHandler = () => boolean;

const initialState: ModalStore = {
	collection: false,
	collectionForm: false,
	confirmation: false,
	duplicates: false,
	index: false,
	manageFolders: false,
	settings: false,
	update: false,
	modelManager: false,
};

function createModalStore() {
	const { subscribe, update } = writable<ModalStore>(initialState);
	let modalData: Partial<Record<ModalType, ModalData>> = {};
	let openOrder: ModalType[] = [];
	const escapeHandlers: Partial<Record<ModalType, EscapeHandler>> = {};

	function setOpen(modal: ModalType, isOpen: boolean) {
		openOrder = openOrder.filter((m) => m !== modal);
		if (isOpen) openOrder.push(modal);
		update((s) => ({ ...s, [modal]: isOpen }));
	}

	function handleEscape(e: KeyboardEvent) {
		if (e.key !== "Escape") return;

		const top = openOrder[openOrder.length - 1];
		if (!top) return;
		if (escapeHandlers[top]?.()) return;
		setOpen(top, false);
	}

	if (typeof window !== "undefined") {
		window.addEventListener("keydown", handleEscape);
	}

	return {
		subscribe,
		open: (modal: ModalType, data?: ModalData) => {
			if (data) modalData[modal] = data;
			else delete modalData[modal];
			setOpen(modal, true);
		},
		close: (modal: ModalType) => setOpen(modal, false),
		getData: (modal: ModalType) => modalData[modal],
		onEscape: (modal: ModalType, handler: EscapeHandler) => {
			escapeHandlers[modal] = handler;
			return () => {
				if (escapeHandlers[modal] === handler) delete escapeHandlers[modal];
			};
		},
	};
}

export const modals = createModalStore();