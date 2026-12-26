//! SQLite model library, TOML settings persistence, bounded LRU runtime cache,
//! and `.zip` library backup/restore.

use std::fs;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use miro_core::{DEFAULT_CACHE_BUDGET_BYTES, QualityLevel, ThemeMode};
use rusqlite::{Connection, params};
use serde::{Deserialize, Serialize};
use thiserror::Error;
use zip::write::SimpleFileOptions;

#[derive(Debug, Error)]
pub enum StoreError {
    #[error("database error: {0}")]
    Db(#[from] rusqlite::Error),
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    #[error("serialization error: {0}")]
    Serde(String),
    #[error("archive error: {0}")]
    Zip(String),
}

/// Summary row for a model in the local library grid.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LibraryEntry {
    pub id: i64,
    pub title: String,
    pub source_path: String,
    pub tags: String,
    pub favorite: bool,
    pub created_at: u64,
    pub config_json: String,
    pub thumbnail_png: Vec<u8>,
}

/// Per-category runtime cache usage snapshot.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CacheStats {
    pub total_bytes: u64,
    pub budget_bytes: u64,
    pub entry_count: usize,
    pub by_category: Vec<(String, u64)>,
}

/// Persistent user preferences saved in TOML.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AppSettings {
    pub theme: ThemeMode,
    pub quality: QualityLevel,
    pub show_stats: bool,
    pub cache_budget_bytes: u64,
}

impl Default for AppSettings {
    fn default() -> Self {
        Self {
            theme: ThemeMode::Dark,
            quality: QualityLevel::High,
            show_stats: true,
            cache_budget_bytes: DEFAULT_CACHE_BUDGET_BYTES,
        }
    }
}

impl AppSettings {
    pub fn load_or_default(path: &Path) -> Self {
        fs::read_to_string(path)
            .ok()
            .and_then(|s| toml::from_str(&s).ok())
            .unwrap_or_default()
    }

    pub fn save(&self, path: &Path) -> Result<(), StoreError> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        let encoded = toml::to_string_pretty(self).map_err(|e| StoreError::Serde(e.to_string()))?;
        fs::write(path, encoded)?;
        Ok(())
    }
}

/// Default OS-appropriate data directory for Miro's library and settings.
pub fn default_data_dir() -> PathBuf {
    if cfg!(windows) {
        std::env::var_os("LOCALAPPDATA")
            .map(|p| PathBuf::from(p).join("miro"))
            .unwrap_or_else(|| PathBuf::from(".miro"))
    } else if let Ok(xdg) = std::env::var("XDG_DATA_HOME") {
        PathBuf::from(xdg).join("miro")
    } else if let Ok(home) = std::env::var("HOME") {
        PathBuf::from(home).join(".local/share/miro")
    } else {
        PathBuf::from(".miro")
    }
}

/// Default OS-appropriate runtime cache directory.
pub fn default_cache_dir() -> PathBuf {
    if cfg!(windows) {
        std::env::var_os("LOCALAPPDATA")
            .map(|p| PathBuf::from(p).join("miro/cache"))
            .unwrap_or_else(|| PathBuf::from(".miro-cache"))
    } else if let Ok(xdg) = std::env::var("XDG_CACHE_HOME") {
        PathBuf::from(xdg).join("miro")
    } else if let Ok(home) = std::env::var("HOME") {
        PathBuf::from(home).join(".cache/miro")
    } else {
        PathBuf::from(".miro-cache")
    }
}

pub struct LibraryStore {
    conn: Connection,
}

impl LibraryStore {
    pub fn open(db_path: &Path) -> Result<Self, StoreError> {
        if let Some(parent) = db_path.parent() {
            fs::create_dir_all(parent)?;
        }
        let conn = Connection::open(db_path)?;
        let store = Self { conn };
        store.migrate()?;
        Ok(store)
    }

    pub fn open_in_memory() -> Result<Self, StoreError> {
        let conn = Connection::open_in_memory()?;
        let store = Self { conn };
        store.migrate()?;
        Ok(store)
    }

    fn migrate(&self) -> Result<(), StoreError> {
        self.conn.execute_batch(
            "CREATE TABLE IF NOT EXISTS models (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                title TEXT NOT NULL,
                source_path TEXT NOT NULL,
                tags TEXT NOT NULL DEFAULT '',
                favorite INTEGER NOT NULL DEFAULT 0,
                created_at INTEGER NOT NULL,
                config_json TEXT NOT NULL,
                thumbnail_png BLOB NOT NULL
            );
            CREATE TABLE IF NOT EXISTS cache_entries (
                key TEXT PRIMARY KEY,
                category TEXT NOT NULL,
                bytes INTEGER NOT NULL,
                last_accessed_at INTEGER NOT NULL
            );",
        )?;
        Ok(())
    }

    pub fn add_model(
        &self,
        title: &str,
        source_path: &str,
        tags: &str,
        config_json: &str,
        thumbnail_png: &[u8],
    ) -> Result<i64, StoreError> {
        let now = unix_now();
        self.conn.execute(
            "INSERT INTO models (title, source_path, tags, favorite, created_at, config_json, thumbnail_png)
             VALUES (?1, ?2, ?3, 0, ?4, ?5, ?6)",
            params![title, source_path, tags, now as i64, config_json, thumbnail_png],
        )?;
        Ok(self.conn.last_insert_rowid())
    }

    pub fn list_models(&self, search: &str, favorites_only: bool) -> Result<Vec<LibraryEntry>, StoreError> {
        let pattern = format!("%{}%", search.trim().to_ascii_lowercase());
        let sql = if favorites_only {
            "SELECT id, title, source_path, tags, favorite, created_at, config_json, thumbnail_png
             FROM models
             WHERE favorite = 1 AND (LOWER(title) LIKE ?1 OR LOWER(tags) LIKE ?1)
             ORDER BY created_at DESC, id DESC"
        } else {
            "SELECT id, title, source_path, tags, favorite, created_at, config_json, thumbnail_png
             FROM models
             WHERE (LOWER(title) LIKE ?1 OR LOWER(tags) LIKE ?1)
             ORDER BY created_at DESC, id DESC"
        };
        let mut stmt = self.conn.prepare(sql)?;
        let rows = stmt.query_map(params![pattern], |row| {
            Ok(LibraryEntry {
                id: row.get(0)?,
                title: row.get(1)?,
                source_path: row.get(2)?,
                tags: row.get(3)?,
                favorite: row.get::<_, i64>(4)? != 0,
                created_at: row.get::<_, i64>(5)? as u64,
                config_json: row.get(6)?,
                thumbnail_png: row.get(7)?,
            })
        })?;
        let mut out = Vec::new();
        for row in rows {
            out.push(row?);
        }
        Ok(out)
    }

    pub fn rename_model(&self, id: i64, new_title: &str) -> Result<(), StoreError> {
        self.conn.execute(
            "UPDATE models SET title = ?1 WHERE id = ?2",
            params![new_title, id],
        )?;
        Ok(())
    }

    pub fn set_favorite(&self, id: i64, favorite: bool) -> Result<(), StoreError> {
        self.conn.execute(
            "UPDATE models SET favorite = ?1 WHERE id = ?2",
            params![i64::from(favorite), id],
        )?;
        Ok(())
    }

    pub fn duplicate_model(&self, id: i64) -> Result<Option<i64>, StoreError> {
        let now = unix_now() as i64;
        let changed = self.conn.execute(
            "INSERT INTO models (title, source_path, tags, favorite, created_at, config_json, thumbnail_png)
             SELECT title || ' (copy)', source_path, tags, favorite, ?1, config_json, thumbnail_png
             FROM models WHERE id = ?2",
            params![now, id],
        )?;
        Ok((changed > 0).then(|| self.conn.last_insert_rowid()))
    }

    pub fn delete_model(&self, id: i64) -> Result<(), StoreError> {
        self.conn
            .execute("DELETE FROM models WHERE id = ?1", params![id])?;
        Ok(())
    }

    /// Record or touch a cached artifact and evict least-recently-used keys if over budget.
    pub fn record_cache_entry(
        &self,
        key: &str,
        category: &str,
        bytes: u64,
        budget_bytes: u64,
        cache_dir: &Path,
    ) -> Result<usize, StoreError> {
        let now = unix_now() as i64;
        self.conn.execute(
            "INSERT INTO cache_entries (key, category, bytes, last_accessed_at)
             VALUES (?1, ?2, ?3, ?4)
             ON CONFLICT(key) DO UPDATE SET bytes = excluded.bytes, last_accessed_at = excluded.last_accessed_at",
            params![key, category, bytes as i64, now],
        )?;
        self.evict_lru(budget_bytes, cache_dir)
    }

    pub fn evict_lru(&self, budget_bytes: u64, cache_dir: &Path) -> Result<usize, StoreError> {
        let mut total: u64 = self.conn.query_row(
            "SELECT COALESCE(SUM(bytes), 0) FROM cache_entries",
            [],
            |r| Ok(r.get::<_, i64>(0)? as u64),
        )?;
        if total <= budget_bytes {
            return Ok(0);
        }
        let mut stmt = self.conn.prepare(
            "SELECT key, bytes FROM cache_entries ORDER BY last_accessed_at ASC",
        )?;
        let rows: Vec<(String, u64)> = stmt
            .query_map([], |r| Ok((r.get(0)?, r.get::<_, i64>(1)? as u64)))?
            .collect::<Result<_, _>>()?;
        drop(stmt);

        let mut evicted = 0usize;
        for (key, bytes) in rows {
            if total <= budget_bytes {
                break;
            }
            let file_path = cache_dir.join(&key);
            if file_path.is_file() {
                let _ = fs::remove_file(&file_path);
            }
            self.conn
                .execute("DELETE FROM cache_entries WHERE key = ?1", params![key])?;
            total = total.saturating_sub(bytes);
            evicted += 1;
        }
        Ok(evicted)
    }

    pub fn cache_stats(&self, budget_bytes: u64) -> Result<CacheStats, StoreError> {
        let (total_bytes, entry_count): (u64, usize) = self.conn.query_row(
            "SELECT COALESCE(SUM(bytes), 0), COUNT(*) FROM cache_entries",
            [],
            |r| Ok((r.get::<_, i64>(0)? as u64, r.get::<_, i64>(1)? as usize)),
        )?;
        let mut stmt = self.conn.prepare(
            "SELECT category, COALESCE(SUM(bytes), 0) FROM cache_entries GROUP BY category ORDER BY category",
        )?;
        let by_category = stmt
            .query_map([], |r| Ok((r.get(0)?, r.get::<_, i64>(1)? as u64)))?
            .collect::<Result<_, _>>()?;
        Ok(CacheStats {
            total_bytes,
            budget_bytes,
            entry_count,
            by_category,
        })
    }

    pub fn clear_cache(&self, cache_dir: &Path) -> Result<(), StoreError> {
        self.conn.execute("DELETE FROM cache_entries", [])?;
        if cache_dir.is_dir() {
            let _ = fs::remove_dir_all(cache_dir);
        }
        Ok(())
    }

    /// Export library metadata and thumbnails as a single `.zip` backup archive.
    pub fn export_backup_zip(&self, out_zip: &Path) -> Result<(), StoreError> {
        if let Some(parent) = out_zip.parent() {
            fs::create_dir_all(parent)?;
        }
        let entries = self.list_models("", false)?;
        let file = fs::File::create(out_zip)?;
        let mut zip = zip::ZipWriter::new(file);
        let opts = SimpleFileOptions::default().compression_method(zip::CompressionMethod::Deflated);

        let manifest: Vec<BackupRecord> = entries
            .iter()
            .map(|e| BackupRecord {
                title: e.title.clone(),
                source_path: e.source_path.clone(),
                tags: e.tags.clone(),
                favorite: e.favorite,
                config_json: e.config_json.clone(),
                thumb_file: format!("thumbs/{}.png", e.id),
            })
            .collect();
        zip.start_file("library.json", opts)
            .map_err(|e| StoreError::Zip(e.to_string()))?;
        let json = serde_json::to_vec_pretty(&manifest)
            .map_err(|e| StoreError::Serde(e.to_string()))?;
        zip.write_all(&json)?;

        for (entry, rec) in entries.iter().zip(&manifest) {
            if !entry.thumbnail_png.is_empty() {
                zip.start_file(&rec.thumb_file, opts)
                    .map_err(|e| StoreError::Zip(e.to_string()))?;
                zip.write_all(&entry.thumbnail_png)?;
            }
        }
        zip.finish().map_err(|e| StoreError::Zip(e.to_string()))?;
        Ok(())
    }

    /// Import entries from a `.zip` backup archive created by `export_backup_zip`.
    pub fn import_backup_zip(&self, in_zip: &Path) -> Result<usize, StoreError> {
        let file = fs::File::open(in_zip)?;
        let mut archive = zip::ZipArchive::new(file).map_err(|e| StoreError::Zip(e.to_string()))?;
        let manifest_bytes = {
            let mut mf = archive
                .by_name("library.json")
                .map_err(|e| StoreError::Zip(e.to_string()))?;
            let mut buf = Vec::new();
            mf.read_to_end(&mut buf)?;
            buf
        };
        let manifest: Vec<BackupRecord> = serde_json::from_slice(&manifest_bytes)
            .map_err(|e| StoreError::Serde(e.to_string()))?;

        let mut count = 0usize;
        for rec in manifest {
            let mut thumb = Vec::new();
            if let Ok(mut tf) = archive.by_name(&rec.thumb_file) {
                let _ = tf.read_to_end(&mut thumb);
            }
            let id = self.add_model(&rec.title, &rec.source_path, &rec.tags, &rec.config_json, &thumb)?;
            if rec.favorite {
                self.set_favorite(id, true)?;
            }
            count += 1;
        }
        Ok(count)
    }
}

#[derive(Serialize, Deserialize)]
struct BackupRecord {
    title: String,
    source_path: String,
    tags: String,
    favorite: bool,
    config_json: String,
    thumb_file: String,
}

fn unix_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn library_crud_search_lru_and_backup_zip() {
        let store = LibraryStore::open_in_memory().unwrap();
        let id = store
            .add_model("Solitaire A", "/models/a.glb", "gold,ring", "{}", b"PNG")
            .unwrap();
        let _id2 = store
            .add_model("Pendant B", "/models/b.glb", "silver", "{}", b"PNG")
            .unwrap();
        store.set_favorite(id, true).unwrap();
        store.rename_model(id, "Solitaire Gold").unwrap();
        assert_eq!(store.list_models("gold", true).unwrap().len(), 1);
        let dup = store.duplicate_model(id).unwrap().unwrap();
        assert_ne!(dup, id);
        assert_eq!(store.list_models("", false).unwrap().len(), 3);

        // LRU eviction test
        let tmp_cache = std::env::temp_dir().join("miro_lru_test_cache");
        let _ = fs::create_dir_all(&tmp_cache);
        store.record_cache_entry("old.bin", "models", 60, 100, &tmp_cache).unwrap();
        store.record_cache_entry("new.bin", "models", 60, 100, &tmp_cache).unwrap();
        let stats = store.cache_stats(100).unwrap();
        assert!(stats.total_bytes <= 100);
        let _ = fs::remove_dir_all(&tmp_cache);

        // Backup ZIP round-trip
        let zip_path = std::env::temp_dir().join("miro_backup_test.zip");
        store.export_backup_zip(&zip_path).unwrap();
        let restored = LibraryStore::open_in_memory().unwrap();
        assert_eq!(restored.import_backup_zip(&zip_path).unwrap(), 3);
        let _ = fs::remove_file(&zip_path);
    }

    #[test]
    fn settings_toml_round_trip() {
        let path = std::env::temp_dir().join("miro_settings_test.toml");
        let s = AppSettings {
            theme: ThemeMode::Light,
            quality: QualityLevel::Ultra,
            show_stats: false,
            cache_budget_bytes: 2 * 1024 * 1024 * 1024,
        };
        s.save(&path).unwrap();
        assert_eq!(AppSettings::load_or_default(&path), s);
        let _ = fs::remove_file(&path);
    }
}
