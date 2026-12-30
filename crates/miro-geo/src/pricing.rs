//! Editable metal and gemstone pricing table for live configurator estimates.

use std::collections::HashMap;
use std::path::Path;

use serde::{Deserialize, Serialize};

/// Placed stone metadata exported in production CSV stone lists and used for pricing.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StoneRecord {
    pub index: usize,
    pub shape: String,
    pub length_mm: f32,
    pub width_mm: f32,
    pub carat: f32,
    pub position_mm: [f32; 3],
    pub setting: String,
}

/// Editable price table loaded from JSON (e.g. `assets/presets/stone_prices.json`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PriceTable {
    pub metal_usd_per_g: HashMap<String, f32>,
    pub stone_usd_per_ct: HashMap<String, f32>,
    pub labor_usd: f32,
}

impl Default for PriceTable {
    fn default() -> Self {
        let metal_usd_per_g = HashMap::from([
            ("yellow_gold_18k".into(), 72.0),
            ("rose_gold_18k".into(), 71.0),
            ("white_gold_18k".into(), 74.0),
            ("platinum_950".into(), 34.0),
            ("silver_925".into(), 1.2),
            ("oxidized_rhodium".into(), 48.0),
        ]);
        let stone_usd_per_ct = HashMap::from([
            ("diamond".into(), 4800.0),
            ("ruby".into(), 2200.0),
            ("sapphire".into(), 1800.0),
            ("emerald".into(), 2600.0),
            ("amethyst".into(), 85.0),
            ("morganite".into(), 240.0),
            ("citrine".into(), 65.0),
        ]);
        Self {
            metal_usd_per_g,
            stone_usd_per_ct,
            labor_usd: 180.0,
        }
    }
}

impl PriceTable {
    pub fn load_or_default(path: &Path) -> Self {
        std::fs::read_to_string(path)
            .ok()
            .and_then(|s| serde_json::from_str(&s).ok())
            .unwrap_or_default()
    }

    pub fn estimate_usd(
        &self,
        metal_id: &str,
        metal_mass_g: f32,
        gem_id: &str,
        gem_ct_total: f32,
    ) -> PriceBreakdown {
        let metal_rate = self.metal_usd_per_g.get(metal_id).copied().unwrap_or(72.0);
        let stone_rate = self.stone_usd_per_ct.get(gem_id).copied().unwrap_or(1000.0);
        let metal_usd = metal_mass_g.max(0.0) * metal_rate;
        let stones_usd = gem_ct_total.max(0.0) * stone_rate;
        let labor_usd = self.labor_usd.max(0.0);
        PriceBreakdown {
            metal_usd,
            stones_usd,
            labor_usd,
            total_usd: metal_usd + stones_usd + labor_usd,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PriceBreakdown {
    pub metal_usd: f32,
    pub stones_usd: f32,
    pub labor_usd: f32,
    pub total_usd: f32,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn computes_price_breakdown() {
        let table = PriceTable::default();
        let p = table.estimate_usd("yellow_gold_18k", 4.0, "diamond", 1.0);
        assert!((p.metal_usd - 288.0).abs() < 1e-3);
        assert!((p.stones_usd - 4800.0).abs() < 1e-3);
        assert!((p.total_usd - (288.0 + 4800.0 + 180.0)).abs() < 1e-3);
    }
}
