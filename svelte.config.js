import adapter from "@sveltejs/adapter-static";
import path from "path";

/** @type {import('@sveltejs/kit').Config} */
const config = {
  kit: {
    adapter: adapter({
      fallback: "index.html",
    }),
      alias: {
          $src: 'src',
          $collectionsStore: path.resolve('./src/lib/stores/collectionsStore.ts'),
          $modelStore: path.resolve('./src/lib/stores/modelStore.ts'),
      }
  },
};

export default config;
