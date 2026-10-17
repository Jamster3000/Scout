export interface Collection {
    id: number;
    name: string;
    description: string | null;
    created_at: number;
    updated_at: number;
}

export interface CollectionItem {
    id: number;
    collection_id: number;
    path: string;
    thumbnail: number[];
    aspect_ratio: number;
    added_at: number;
}