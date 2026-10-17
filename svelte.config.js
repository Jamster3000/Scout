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
          $types: 'src/lib/types',
      }
  },
};

export default config;
