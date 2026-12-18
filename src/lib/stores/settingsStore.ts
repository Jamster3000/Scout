import {writable} from "svelte/store"

export interface AppSettings {
    model_family: String;
    image_model: String;
    text_model: String;
    thumbnail_size: String;
    image_layout: String;
    excluded_file_types: String;
    notify_on_complete: String;
    prompt_delete_db: String;
    prompt_delete_system: String;
    deduplicate_mode: String;
    auto_deduplicate: String;
}

export const appSettings = writable<AppSettings>({
    model_family: "CLIP ViT-B-16",
    image_model: "",
    text_model: "",
    thumbnail_size: "224",
    image_layout: "grid",
    excluded_file_types: "",
    notify_on_complete: "1",
    prompt_delete_db: "1",
    prompt_delete_system: "1",
    deduplicate_mode: "db",
    auto_deduplicate: "0",
})