import adapter from "@sveltejs/adapter-static";
import path from "path";

/** @type {import('@sveltejs/kit').Config} */
const config = {
    kit: {
        adapter: adapter({
            fallback: "index.html",
        }),
        alias: {
            $src: path.resolve("./src"),
            $types: path.resolve("./src/lib/types"),
            $modalStore: path.resolve("./src/lib/stores/modalStore"),
            $components: path.resolve("./src/components")
        },
    },
};

export default config;