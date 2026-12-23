//! DXGI adapter enumeration and DirectML device ID mapping.
//!
//! DirectML identifies adapters by the same index that DXGI `EnumAdapters1` uses.
//! We therefore enumerate every adapter (including software adapters) and use the
//! enumeration index as `device_id`, so the ID shown by `pixlift list-gpus`
//! matches the ID passed to `DirectML::with_device_id`.

use anyhow::{Context, Result};
use serde::Serialize;
use windows::Win32::Graphics::Dxgi::{
    CreateDXGIFactory1, IDXGIFactory1, DXGI_ADAPTER_FLAG_SOFTWARE,
};

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct GpuAdapter {
    /// DirectML / DXGI adapter index.
    pub device_id: i32,
    pub name: String,
    pub dedicated_vram_mb: u64,
    pub is_software: bool,
}

/// Enumerate all DXGI adapters in `EnumAdapters1` order. Nothing is skipped, so
/// `device_id` stays 1:1 with DirectML's adapter index.
pub fn enumerate_gpus() -> Result<Vec<GpuAdapter>> {
    let factory: IDXGIFactory1 =
        unsafe { CreateDXGIFactory1() }.context("Failed to create DXGI factory")?;

    let mut adapters = Vec::new();
    let mut index: u32 = 0;
    loop {
        let adapter = match unsafe { factory.EnumAdapters1(index) } {
            Ok(adapter) => adapter,
            // DXGI_ERROR_NOT_FOUND marks the end of the adapter list.
            Err(_) => break,
        };
        let desc = unsafe { adapter.GetDesc1() }
            .with_context(|| format!("Failed to read DXGI adapter {index} description"))?;

        let name = String::from_utf16_lossy(&desc.Description)
            .trim_matches('\0')
            .trim()
            .to_string();
        let flags_software = (desc.Flags & (DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32)) != 0;
        let name_software = name.to_ascii_lowercase().contains("microsoft basic render");
        let is_software = flags_software || name_software;
        let dedicated_vram_mb = (desc.DedicatedVideoMemory as u64) / (1024 * 1024);

        adapters.push(GpuAdapter {
            device_id: index as i32,
            name,
            dedicated_vram_mb,
            is_software,
        });
        index += 1;
    }
    Ok(adapters)
}

/// Pick the highest-VRAM non-software adapter. On a laptop this picks the
/// dedicated GPU (e.g. NVIDIA RTX) over integrated graphics.
pub fn recommended_gpu(adapters: &[GpuAdapter]) -> Option<&GpuAdapter> {
    adapters
        .iter()
        .filter(|a| !a.is_software)
        .max_by_key(|a| a.dedicated_vram_mb)
        .or_else(|| adapters.iter().find(|a| !a.is_software))
        .or_else(|| adapters.first())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gpu(device_id: i32, name: &str, vram: u64, is_software: bool) -> GpuAdapter {
        GpuAdapter {
            device_id,
            name: name.to_string(),
            dedicated_vram_mb: vram,
            is_software,
        }
    }

    #[test]
    fn recommends_dedicated_gpu_over_integrated() {
        let gpus = vec![
            gpu(0, "Intel(R) Iris(R) Xe Graphics", 128, false),
            gpu(1, "NVIDIA GeForce RTX 4060 Laptop GPU", 8188, false),
            gpu(2, "Microsoft Basic Render Driver", 0, true),
        ];
        let rec = recommended_gpu(&gpus).expect("a GPU should be recommended");
        assert_eq!(rec.device_id, 1);
        assert_eq!(rec.name, "NVIDIA GeForce RTX 4060 Laptop GPU");
    }

    #[test]
    fn ignores_software_adapter_with_huge_reported_vram() {
        let gpus = vec![
            gpu(0, "Microsoft Basic Render Driver", 16384, true),
            gpu(1, "AMD Radeon(TM) Graphics", 512, false),
        ];
        assert_eq!(recommended_gpu(&gpus).map(|g| g.device_id), Some(1));
    }

    #[test]
    fn falls_back_when_only_software_adapters_exist() {
        let gpus = vec![gpu(0, "Microsoft Basic Render Driver", 0, true)];
        assert_eq!(recommended_gpu(&gpus).map(|g| g.device_id), Some(0));
        assert!(recommended_gpu(&[]).is_none());
    }
}
