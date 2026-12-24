//! Pure-Rust batch queue model and path helpers for PixLift.
//!
//! The GUI and CLI can build queues from files and folders without touching
//! the ONNX runtime.

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MediaKind {
    Image,
    Video,
}

impl MediaKind {
    pub fn from_path(path: &Path) -> Option<Self> {
        let ext = path.extension()?.to_str()?.to_ascii_lowercase();
        const IMAGE: &[&str] = &["png", "jpg", "jpeg", "webp", "bmp", "tiff", "tif"];
        const VIDEO: &[&str] = &["mp4", "mkv", "mov", "webm", "avi"];
        if IMAGE.contains(&ext.as_str()) {
            Some(Self::Image)
        } else if VIDEO.contains(&ext.as_str()) {
            Some(Self::Video)
        } else {
            None
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum QueueStatus {
    Pending,
    Running { label: String, progress: f32 },
    Done { output_path: PathBuf, elapsed_secs: f32 },
    Failed(String),
    Skipped(String),
}

#[derive(Debug, Clone, PartialEq)]
pub struct QueueItem {
    pub id: u64,
    pub input_path: PathBuf,
    pub kind: MediaKind,
    pub status: QueueStatus,
    pub output_path: Option<PathBuf>,
}

#[derive(Debug, Default)]
pub struct BatchQueue {
    pub items: Vec<QueueItem>,
    pub next_id: u64,
}

impl BatchQueue {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn enqueue(&mut self, path: PathBuf) -> Option<u64> {
        let kind = MediaKind::from_path(&path)?;
        if self.next_id == 0 {
            self.next_id = 1;
        }
        let id = self.next_id;
        self.next_id += 1;
        self.items.push(QueueItem {
            id,
            input_path: path,
            kind,
            status: QueueStatus::Pending,
            output_path: None,
        });
        Some(id)
    }

    pub fn enqueue_item(&mut self, item: QueueItem) {
        self.items.push(item);
    }

    pub fn remove(&mut self, id: u64) {
        self.items.retain(|item| item.id != id);
    }

    pub fn move_up(&mut self, id: u64) {
        if let Some(pos) = self.items.iter().position(|item| item.id == id) {
            if pos > 0 {
                self.items.swap(pos, pos - 1);
            }
        }
    }

    pub fn move_down(&mut self, id: u64) {
        if let Some(pos) = self.items.iter().position(|item| item.id == id) {
            if pos + 1 < self.items.len() {
                self.items.swap(pos, pos + 1);
            }
        }
    }

    pub fn retry_failed(&mut self) {
        for item in &mut self.items {
            if matches!(item.status, QueueStatus::Failed(_)) {
                item.status = QueueStatus::Pending;
            }
        }
    }

    pub fn clear_done(&mut self) {
        self.items.retain(|item| !matches!(item.status, QueueStatus::Done { .. }));
    }

    pub fn next_pending_index(&self) -> Option<usize> {
        self.items.iter().position(|item| matches!(item.status, QueueStatus::Pending))
    }
}

// Free-function helpers operating on a Vec<QueueItem>.

static FREE_ID_COUNTER: AtomicU64 = AtomicU64::new(1);

pub fn enqueue(items: &mut Vec<QueueItem>, path: PathBuf) -> Option<u64> {
    let kind = MediaKind::from_path(&path)?;
    let id = FREE_ID_COUNTER.fetch_add(1, Ordering::Relaxed);
    items.push(QueueItem {
        id,
        input_path: path,
        kind,
        status: QueueStatus::Pending,
        output_path: None,
    });
    Some(id)
}

pub fn enqueue_item(items: &mut Vec<QueueItem>, item: QueueItem) {
    items.push(item);
}

pub fn remove(items: &mut Vec<QueueItem>, id: u64) {
    items.retain(|item| item.id != id);
}

pub fn move_up(items: &mut Vec<QueueItem>, id: u64) {
    if let Some(pos) = items.iter().position(|item| item.id == id) {
        if pos > 0 {
            items.swap(pos, pos - 1);
        }
    }
}

pub fn move_down(items: &mut Vec<QueueItem>, id: u64) {
    if let Some(pos) = items.iter().position(|item| item.id == id) {
        if pos + 1 < items.len() {
            items.swap(pos, pos + 1);
        }
    }
}

pub fn retry_failed(items: &mut Vec<QueueItem>) {
    for item in items {
        if matches!(item.status, QueueStatus::Failed(_)) {
            item.status = QueueStatus::Pending;
        }
    }
}

pub fn clear_done(items: &mut Vec<QueueItem>) {
    items.retain(|item| !matches!(item.status, QueueStatus::Done { .. }));
}

pub fn next_pending_index(items: &[QueueItem]) -> Option<usize> {
    items.iter().position(|item| matches!(item.status, QueueStatus::Pending))
}

pub fn collect_supported_media(paths: &[PathBuf]) -> Vec<PathBuf> {
    let mut collected: Vec<PathBuf> = Vec::new();
    for path in paths {
        if path.is_dir() {
            let mut entries: Vec<PathBuf> = std::fs::read_dir(path)
                .ok()
                .into_iter()
                .flat_map(|rd| rd.filter_map(|e| e.ok()).map(|e| e.path()).collect::<Vec<_>>())
                .filter(|p| p.is_file() && MediaKind::from_path(p).is_some())
                .collect();
            entries.sort();
            collected.extend(entries);
        } else if path.is_file() && MediaKind::from_path(path).is_some() {
            collected.push(path.clone());
        }
    }

    // Deduplicate by canonical path.
    let mut seen: HashSet<PathBuf> = HashSet::new();
    let mut unique: Vec<PathBuf> = Vec::new();
    for path in collected {
        let key = path.canonicalize().unwrap_or_else(|_| path.clone());
        if seen.insert(key) {
            unique.push(path);
        }
    }
    unique.sort();
    unique
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    #[test]
    fn build_output_path_appends_suffix() {
        let dir = std::env::temp_dir().join("pixlift_batch_test");
        let _ = fs::create_dir_all(&dir);
        let input = dir.join("clip.mp4");
        fs::write(&input, b"").unwrap();
        let existing = HashSet::new();
        let first = build_batch_output_path(&input, MediaKind::Video, 2, Some(&dir), &existing);
        assert_eq!(first.file_name().unwrap(), "clip_2x.mp4");
        // Simulate collision.
        fs::write(&first, b"").unwrap();
        let mut existing2 = HashSet::new();
        existing2.insert(first.clone());
        let second = build_batch_output_path(&input, MediaKind::Video, 2, Some(&dir), &existing2);
        assert_eq!(second.file_name().unwrap(), "clip_2x_2.mp4");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn collect_filters_and_dedupes() {
        let dir = std::env::temp_dir().join("pixlift_collect_test");
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("a.png"), b"").unwrap();
        fs::write(dir.join("b.txt"), b"").unwrap();
        let out = collect_supported_media(&[dir.clone()]);
        assert_eq!(out.len(), 1);
        let _ = fs::remove_dir_all(&dir);
    }
}

pub fn build_batch_output_path(
    input: &Path,
    kind: MediaKind,
    scale: u32,
    output_dir: Option<&Path>,
    existing_names: &HashSet<PathBuf>,
) -> PathBuf {
    let base_dir = output_dir
        .map(PathBuf::from)
        .or_else(|| input.parent().map(PathBuf::from))
        .unwrap_or_else(|| PathBuf::from("."));

    let stem = input
        .file_stem()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("output");

    let ext = match kind {
        MediaKind::Image => "png".to_string(),
        MediaKind::Video => {
            let in_ext = input
                .extension()
                .and_then(|e| e.to_str())
                .map(|e| e.to_ascii_lowercase())
                .unwrap_or_default();
            match in_ext.as_str() {
                "mkv" | "webm" => "mkv",
                "mov" => "mov",
                _ => "mp4",
            }
            .to_string()
        }
    };

    let mut candidate = base_dir.join(format!("{stem}_{scale}x.{ext}"));
    if !candidate.exists() && !existing_names.contains(&candidate) {
        return candidate;
    }

    let mut i: u32 = 2;
    loop {
        candidate = base_dir.join(format!("{stem}_{scale}x_{i}.{ext}"));
        if !candidate.exists() && !existing_names.contains(&candidate) {
            return candidate;
        }
        i += 1;
    }
}
