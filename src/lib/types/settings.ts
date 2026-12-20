export type SettingType = "string" | "int" | "bool" | "enum";

export interface SettingCategory {
	id: string;
	label: string;
}

export interface SettingDef {
	key: string;
	type: SettingType;
	default: string;
	category: string;
	after_change?: string;
	label: string;
	description?: string;
	options?: string[];
	min?: number;
	max?: number;
	step?: number;
}

export type AppSettings = Record<string, string>;