<script lang="ts">
    import CollectionsModal from "#components/app/modal/collections/CollectionsModal.svelte";
    import IndexModal from "#components/app/modal/IndexModal.svelte";
    import ManageFoldersModal from "#components/app/modal/ManageFolders/ManageFoldersModal.svelte";
    import SettingsModal from "#components/app//modal/settings/SettingsModal.svelte";
    import DuplicatesModal from "#components/app/modal/DuplicatesModal.svelte";
    import ConfirmModal from "#components/app/modal/ConfirmModal.svelte";
    import UpdateModal from "#components/app/modal/UpdateModal.svelte";
    import ModelManagerModal from "#components/app/modal/settings/ModelManagerModal.svelte";
</script>

<CollectionsModal />
<ManageFoldersModal />
<IndexModal />
<SettingsModal />
<DuplicatesModal />
<ModelManagerModal />
<ConfirmModal/>
<UpdateModal />