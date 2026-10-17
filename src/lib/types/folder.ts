export interface Folder {
	path: string;
	auto_index: boolean;
	image_count: number | null;
	last_indexed: number | null;
	last_image_path: string | null;
}