<script lang="ts">
	import Header from "#components/app/Header.svelte";
	import Gallery from "#components/app/Gallery.svelte"
	import DragOver from "#components/app/DragOver.svelte";
	import {handleKeydown, handleWindowClick} from "#lib/selection.ts";
	import ModalRegistry from "#components/app/modal/ModalRegistry.svelte";
</script>

<svelte:window onkeydown={handleKeydown} onclick={handleWindowClick} />

<ModalRegistry/>

<div class="app">
	<DragOver />
	<Header />
	<Gallery subtitle="Search for images or drag and drop files here. TEST"/>
</div>

<style>
	.app {
		display: flex;
		flex-direction: column;
		height: 100vh;
		background: var(--background);
		position: relative;
	}
</style>