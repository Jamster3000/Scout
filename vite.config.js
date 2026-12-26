/// <reference types="vitest/config" />
import {defineConfig} from "vite";
import {sveltekit} from "@sveltejs/kit/vite";
import adapter from "@sveltejs/adapter-static";

// @ts-expect-error process is a nodejs global

const dirname = import.meta.dirname;

// More info at: https://storybook.js.org/docs/next/writing-tests/integrations/vitest-addon
const host = process.env.TAURI_DEV_HOST;
// https://vite.dev/config/
export default defineConfig(async () => ({
    plugins: [
        // SvelteKit 3: configuration lives here instead of svelte.config.js
        sveltekit({
            adapter: adapter({
                fallback: "index.html",
            }),
        }),
    ],
    clearScreen: false,
    server: {
        port: 1420,
        strictPort: true,
        host: host || false,
        hmr: host ? {
            protocol: "ws",
            host,
            port: 1421
        } : undefined,
        watch: {
            ignored: ["**/src-tauri/**"]
        }
    }
}));