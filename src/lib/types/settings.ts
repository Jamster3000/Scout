export type SettingType = "string" | "int" | "bool" | "enum";

export interface SettingDef {
	key: string;
	type: SettingType;
	default: string;
	label: string;
	options?: string[];
	min?: number;
	max?: number;
}

export type AppSettings = Record<string, string>;