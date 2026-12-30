use serde::Deserialize;

#[derive(Deserialize)]
pub struct SettingsFile {
    pub settings: Vec<SettingDef>,
}

#[derive(Deserialize)]
pub struct SettingDef {
    pub key: String,
    #[serde(rename = "type")]
    pub kind: String,
    pub default: String,
    #[serde(default)]
    pub options: Option<Vec<String>>,
    #[serde(default)]
    pub min: Option<i64>,
    #[serde(default)]
    pub max: Option<i64>,
}
