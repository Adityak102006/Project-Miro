//! Ring & wedding band configurator panel UI (uses `theme.rs` tokens and `widgets.rs`).

use miro_core::{MaterialPreset, MetalFinish};
use miro_geo::{
    BandParams, EdgeStyle, EngravingSide, HeadStyle, RingParams, SettingType, ShankProfile,
    StoneShape, estimate_stone_carat, inner_diameter_mm_to_eu_size, inner_diameter_mm_to_uk_size,
    us_ring_size_to_inner_diameter_mm,
};

use super::theme::Palette;
use super::widgets::{labeled_slider, property_row, section_header};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConfigMode {
    Ring,
    Band,
}

#[derive(Default)]
pub struct ConfigUiActions {
    pub rebuild: bool,
    pub export_stl: bool,
    pub export_csv: bool,
    pub import_profile: bool,
    pub clear_profile: bool,
}

#[allow(clippy::too_many_arguments)]
pub fn draw_configurator_panel(
    ui: &mut egui::Ui,
    palette: Palette,
    mode: &mut ConfigMode,
    ring: &mut RingParams,
    band: &mut BandParams,
    metals: &[MaterialPreset],
    gems: &[MaterialPreset],
) -> ConfigUiActions {
    let mut act = ConfigUiActions::default();

    ui.horizontal(|ui| {
        if ui.selectable_value(mode, ConfigMode::Ring, "Ring").changed() {
            act.rebuild = true;
        }
        if ui.selectable_value(mode, ConfigMode::Band, "Wedding band").changed() {
            act.rebuild = true;
        }
    });

    match mode {
        ConfigMode::Ring => {
            section_header(ui, palette, "Shank");
            property_row(ui, palette, "Profile", |ui| {
                egui::ComboBox::from_id_salt("cfg_ring_prof")
                    .selected_text(ring.shank_profile.label())
                    .show_ui(ui, |ui| {
                        for p in ShankProfile::ALL {
                            if ui.selectable_value(&mut ring.shank_profile, p, p.label()).changed() {
                                act.rebuild = true;
                            }
                        }
                    });
            });
            if labeled_slider(ui, palette, "Width", &mut ring.shank_width_mm, 1.4..=6.0, "mm").changed() {
                act.rebuild = true;
            }
            if labeled_slider(ui, palette, "Thickness", &mut ring.shank_thickness_mm, 1.1..=3.2, "mm").changed() {
                act.rebuild = true;
            }
            if labeled_slider(ui, palette, "Size US", &mut ring.us_ring_size, 3.0..=14.0, "").changed() {
                act.rebuild = true;
            }
            let d = us_ring_size_to_inner_diameter_mm(ring.us_ring_size);
            property_row(ui, palette, "Equiv.", |ui| {
                ui.monospace(format!(
                    "{d:.1} mm · UK {} · EU {:.0}",
                    inner_diameter_mm_to_uk_size(d),
                    inner_diameter_mm_to_eu_size(d)
                ));
            });

            section_header(ui, palette, "Head and stones");
            property_row(ui, palette, "Head", |ui| {
                egui::ComboBox::from_id_salt("cfg_ring_head")
                    .selected_text(ring.head_style.label())
                    .show_ui(ui, |ui| {
                        for h in HeadStyle::ALL {
                            if ui.selectable_value(&mut ring.head_style, h, h.label()).changed() {
                                act.rebuild = true;
                            }
                        }
                    });
            });
            property_row(ui, palette, "Setting", |ui| {
                egui::ComboBox::from_id_salt("cfg_ring_set")
                    .selected_text(ring.setting_type.label())
                    .show_ui(ui, |ui| {
                        for s in SettingType::ALL {
                            if ui.selectable_value(&mut ring.setting_type, s, s.label()).changed() {
                                act.rebuild = true;
                            }
                        }
                    });
            });
            property_row(ui, palette, "Shape", |ui| {
                egui::ComboBox::from_id_salt("cfg_ring_shape")
                    .selected_text(ring.stone_shape.label())
                    .show_ui(ui, |ui| {
                        for s in StoneShape::ALL {
                            if ui.selectable_value(&mut ring.stone_shape, s, s.label()).changed() {
                                act.rebuild = true;
                            }
                        }
                    });
            });
            if labeled_slider(ui, palette, "Stone", &mut ring.stone_size_mm, 3.0..=11.0, "mm").changed() {
                act.rebuild = true;
            }
            let ct = estimate_stone_carat(ring.stone_shape, ring.stone_size_mm);
            property_row(ui, palette, "Center ct", |ui| {
                ui.monospace(format!("{ct:.2} ct"));
            });
            if ring.head_style == HeadStyle::Halo {
                let mut cnt = ring.stone_count.clamp(12, 24) as f32;
                if labeled_slider(ui, palette, "Halo cnt", &mut cnt, 12.0..=24.0, "").changed() {
                    ring.stone_count = cnt.round() as usize;
                    act.rebuild = true;
                }
            }

            section_header(ui, palette, "Materials");
            property_row(ui, palette, "Metal", |ui| {
                let cur = metals
                    .iter()
                    .find(|m| m.id == ring.metal_preset_id)
                    .map(|m| m.name.as_str())
                    .unwrap_or("Metal");
                egui::ComboBox::from_id_salt("cfg_ring_metal")
                    .selected_text(cur)
                    .show_ui(ui, |ui| {
                        for m in metals {
                            if ui.selectable_value(&mut ring.metal_preset_id, m.id.clone(), &m.name).changed() {
                                act.rebuild = true;
                            }
                        }
                    });
            });
            property_row(ui, palette, "Gem", |ui| {
                let cur = gems
                    .iter()
                    .find(|g| g.id == ring.gem_preset_id)
                    .map(|g| g.name.as_str())
                    .unwrap_or("Gem");
                egui::ComboBox::from_id_salt("cfg_ring_gem")
                    .selected_text(cur)
                    .show_ui(ui, |ui| {
                        for g in gems {
                            if ui.selectable_value(&mut ring.gem_preset_id, g.id.clone(), &g.name).changed() {
                                act.rebuild = true;
                            }
                        }
                    });
            });
        }
        ConfigMode::Band => {
            section_header(ui, palette, "Profile");
            property_row(ui, palette, "Cross-sec", |ui| {
                egui::ComboBox::from_id_salt("cfg_band_prof")
                    .selected_text(band.profile.label())
                    .show_ui(ui, |ui| {
                        for p in ShankProfile::ALL {
                            if ui.selectable_value(&mut band.profile, p, p.label()).changed() {
                                band.custom_profile_pts = None;
                                act.rebuild = true;
                            }
                        }
                    });
            });
            ui.horizontal(|ui| {
                if ui.small_button("Import SVG/DXF").clicked() {
                    act.import_profile = true;
                }
                if band.custom_profile_pts.is_some() && ui.small_button("Clear curve").clicked() {
                    act.clear_profile = true;
                }
            });
            property_row(ui, palette, "Edge", |ui| {
                egui::ComboBox::from_id_salt("cfg_band_edge")
                    .selected_text(band.edge_style.label())
                    .show_ui(ui, |ui| {
                        for e in EdgeStyle::ALL {
                            if ui.selectable_value(&mut band.edge_style, e, e.label()).changed() {
                                act.rebuild = true;
                            }
                        }
                    });
            });
            property_row(ui, palette, "Finish", |ui| {
                egui::ComboBox::from_id_salt("cfg_band_fin")
                    .selected_text(band.finish.label())
                    .show_ui(ui, |ui| {
                        for f in MetalFinish::ALL {
                            if ui.selectable_value(&mut band.finish, f, f.label()).changed() {
                                act.rebuild = true;
                            }
                        }
                    });
            });
            if labeled_slider(ui, palette, "Width", &mut band.width_mm, 2.0..=10.0, "mm").changed() {
                act.rebuild = true;
            }
            if labeled_slider(ui, palette, "Thickness", &mut band.thickness_mm, 1.2..=4.0, "mm").changed() {
                act.rebuild = true;
            }
            if labeled_slider(ui, palette, "Size US", &mut band.us_ring_size, 3.0..=15.0, "").changed() {
                act.rebuild = true;
            }

            section_header(ui, palette, "Inlay groove");
            if ui.checkbox(&mut band.inlay_enabled, "Enable inlay").changed() {
                act.rebuild = true;
            }
            if band.inlay_enabled {
                if labeled_slider(ui, palette, "Inlay w", &mut band.inlay_width_mm, 0.5..=5.0, "mm").changed() {
                    act.rebuild = true;
                }
                if labeled_slider(ui, palette, "Depth", &mut band.inlay_depth_mm, 0.1..=1.2, "mm").changed() {
                    act.rebuild = true;
                }
                property_row(ui, palette, "Inlay mtl", |ui| {
                    let cur = metals
                        .iter()
                        .find(|m| m.id == band.inlay_metal_preset_id)
                        .map(|m| m.name.as_str())
                        .unwrap_or("Metal");
                    egui::ComboBox::from_id_salt("cfg_inlay_mtl")
                        .selected_text(cur)
                        .show_ui(ui, |ui| {
                            for m in metals {
                                if ui
                                    .selectable_value(&mut band.inlay_metal_preset_id, m.id.clone(), &m.name)
                                    .changed()
                                {
                                    act.rebuild = true;
                                }
                            }
                        });
                });
            }

            section_header(ui, palette, "Engraving");
            if ui
                .add(egui::TextEdit::singleline(&mut band.engraving_text).hint_text("Text (e.g. MIRO 2026)"))
                .changed()
            {
                act.rebuild = true;
            }
            ui.horizontal(|ui| {
                if ui.selectable_value(&mut band.engraving_side, EngravingSide::Inside, "Inside").changed() {
                    act.rebuild = true;
                }
                if ui.selectable_value(&mut band.engraving_side, EngravingSide::Outside, "Outside").changed() {
                    act.rebuild = true;
                }
            });
            if labeled_slider(ui, palette, "Text size", &mut band.engraving_size_mm, 0.8..=3.2, "mm").changed() {
                act.rebuild = true;
            }
            if labeled_slider(ui, palette, "Depth", &mut band.engraving_depth_mm, 0.05..=0.45, "mm").changed() {
                act.rebuild = true;
            }

            section_header(ui, palette, "Metal");
            property_row(ui, palette, "Metal", |ui| {
                let cur = metals
                    .iter()
                    .find(|m| m.id == band.metal_preset_id)
                    .map(|m| m.name.as_str())
                    .unwrap_or("Metal");
                egui::ComboBox::from_id_salt("cfg_band_metal")
                    .selected_text(cur)
                    .show_ui(ui, |ui| {
                        for m in metals {
                            if ui.selectable_value(&mut band.metal_preset_id, m.id.clone(), &m.name).changed() {
                                act.rebuild = true;
                            }
                        }
                    });
            });
        }
    }

    section_header(ui, palette, "Production export");
    ui.horizontal(|ui| {
        if ui.button("Export STL").clicked() {
            act.export_stl = true;
        }
        if ui.button("Stone CSV").clicked() {
            act.export_csv = true;
        }
    });

    act
}
