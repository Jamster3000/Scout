export interface AppSettings {
	model_family: string;
	image_model: string;
	text_model: string;
	thumbnail_size: string;
	image_layout: string;
	excluded_file_types: string;
	notify_on_complete: string;
	prompt_delete_db: string;
	prompt_delete_system: string;
	deduplicate_mode: string;
	auto_deduplicate: string;
}