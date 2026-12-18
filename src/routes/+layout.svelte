<script lang="ts">
    import '../app.css';
    import {onMount} from "svelte";
    import {initApp} from "$lib/appService";

    let { children } = $props();

  onMount(() => {
      initApp();
  })
</script>

{@render children()}