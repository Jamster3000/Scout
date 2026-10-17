import { writable } from 'svelte/store';

export type ModalType =
    | 'collection'
	| 'deleteConfirmation'
	| 'duplicates'
	| 'index'
	| 'manageFolders'
	| 'settings';

type ModalStore = Record<ModalType, boolean>;
type ModalData = Record<string, unknown>;

const initialState: ModalStore = {
    collection: false,
	deleteConfirmation: false,
	duplicates: false,
	index: false,
	manageFolders: false,
	settings: false,
};

function createModalStore() {
    const { subscribe, update, set } = writable<ModalStore>(initialState);
	let modalData: Partial<Record<ModalType, ModalData>> = {};

	return {
		subscribe,
		open: (modal: ModalType, data?: Record<string, any>) => {
			if (data) modalData[modal] = data;
			update((s) => ({ ...s, [modal]: true }));
		},
		isOpen: (modal: ModalType) => {
			let isOpen = false;
			subscribe((s) => {
				isOpen = s[modal];
			})();
			return isOpen;
		},
		close: (modal: ModalType) => update((s) => ({ ...s, [modal]: false })),
		toggle: (modal: ModalType) => update((s) => ({ ...s, [modal]: !s[modal] })),
		closeAll: () => {
			modalData = {};
			set(initialState);
		},
		getData: (modal: ModalType) => modalData[modal],
	};
}

export const modals = createModalStore();