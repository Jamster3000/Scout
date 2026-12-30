import {invoke} from '@tauri-apps/api/core';
import type {Collection, CollectionItem} from "#lib/types/collection.ts";

export async function getImageCollections(imagePath: string): Promise<Collection[]> {
    return await invoke("get_image_collections", { imagePath });
}

export async function getCollections(): Promise<Collection[]> {
    return await invoke("get_collections");
}

export async function addToCollection(collectionId: number, imagePath: string): Promise<void> {
    await invoke("add_to_collection", { collectionId, imagePath });
}

export async function removeFromCollection(collectionId: number, imagePath: string): Promise<void> {
    await invoke("remove_from_collection", { collectionId, imagePath });
}

export async function getCollectionItems(collectionId: number): Promise<CollectionItem[]> {
    return await invoke("get_collection_items", { collectionId });
}

export async function createCollection(name: string, description: string | null): Promise<number> {
    return await invoke("create_collection", { name, description });
}

export async function deleteCollection(collectionId: number): Promise<void> {
    await invoke("delete_collection", { collectionId });
}

export async function renameCollection(collectionId: number, newName: string, newDescription: string | null): Promise<void> {
    await invoke("rename_collection", { collectionId, newName, newDescription });
}