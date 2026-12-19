<script lang="ts">
    import '../app.css';
    import {onMount} from "svelte";
    import {listen} from "@tauri-apps/api/event";
    import {initApp, refreshIndexedCount} from "$lib/appService";

    let { children } = $props();

  onMount(() => {
      const unlistenPromise = listen("index-complete", () => {
          refreshIndexedCount();
      });

      initApp();

      return () => {
          unlistenPromise.then((unlisten) => unlisten());
      }
  })
</script>

{@render children()}