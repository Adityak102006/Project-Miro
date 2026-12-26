//! Single source of truth for Miro's visual design tokens and egui theme.
//!
//! Follows section 0.2 strictly: neutral dark/light grays, one warm gold accent,
//! cyan reserved for 3D selection/gizmo, 4 px max corner radius, 1 px hairline
//! borders, 4 px / 8 px spacing grid, sentence case, tabular numerals.

use egui::{Color32, CornerRadius, FontId, Margin, Stroke, TextStyle, Visuals};
use miro_core::ThemeMode;

pub const SPACE_XS: f32 = 4.0;
pub const SPACE_SM: f32 = 8.0;
pub const RADIUS: u8 = 4;
pub const BORDER_WIDTH: f32 = 1.0;

/// Cyan reserved strictly for 3D viewport selection outlines and gizmos.
pub const GIZMO_CYAN: Color32 = Color32::from_rgb(0x38, 0xBD, 0xF8);

#[derive(Debug, Clone, Copy)]
pub struct Palette {
    pub canvas: Color32,
    pub panel: Color32,
    pub surface: Color32,
    pub elevated: Color32,
    pub border: Color32,
    pub text: Color32,
    pub text_muted: Color32,
    pub accent: Color32,
    pub selection_bg: Color32,
}

impl Palette {
    pub fn for_mode(mode: ThemeMode) -> Self {
        match mode {
            ThemeMode::Dark => Self {
                canvas: Color32::from_rgb(0x0B, 0x0D, 0x12),
                panel: Color32::from_rgb(0x11, 0x14, 0x1B),
                surface: Color32::from_rgb(0x16, 0x1A, 0x22),
                elevated: Color32::from_rgb(0x1E, 0x23, 0x2C),
                border: Color32::from_rgb(0x28, 0x2F, 0x3A),
                text: Color32::from_rgb(0xE6, 0xE9, 0xEF),
                text_muted: Color32::from_rgb(0x9A, 0xA3, 0xB2),
                accent: Color32::from_rgb(0xE2, 0xB1, 0x5A),
                selection_bg: Color32::from_rgb(0x25, 0x22, 0x1B),
            },
            ThemeMode::Light => Self {
                canvas: Color32::from_rgb(0xE5, 0xE7, 0xEC),
                panel: Color32::from_rgb(0xF2, 0xF3, 0xF6),
                surface: Color32::from_rgb(0xFF, 0xFF, 0xFF),
                elevated: Color32::from_rgb(0xE9, 0xEC, 0xF1),
                border: Color32::from_rgb(0xCE, 0xD3, 0xDC),
                text: Color32::from_rgb(0x16, 0x19, 0x20),
                text_muted: Color32::from_rgb(0x4E, 0x55, 0x63),
                // Darker warm gold on light backgrounds to maintain WCAG AA contrast.
                accent: Color32::from_rgb(0xA8, 0x79, 0x28),
                selection_bg: Color32::from_rgb(0xF4, 0xEC, 0xDC),
            },
        }
    }
}

pub fn apply_theme(ctx: &egui::Context, mode: ThemeMode) {
    let p = Palette::for_mode(mode);
    let cr = CornerRadius::same(RADIUS);

    let mut style = (*ctx.global_style()).clone();
    style.text_styles.insert(TextStyle::Body, FontId::proportional(12.5));
    style.text_styles.insert(TextStyle::Button, FontId::proportional(12.5));
    style.text_styles.insert(TextStyle::Small, FontId::proportional(11.5));
    style.text_styles.insert(TextStyle::Heading, FontId::proportional(13.0));
    style.text_styles.insert(TextStyle::Monospace, FontId::monospace(12.0));

    style.spacing.item_spacing = egui::vec2(SPACE_SM, SPACE_XS);
    style.spacing.button_padding = egui::vec2(SPACE_SM, SPACE_XS);
    style.spacing.window_margin = Margin::same(SPACE_SM as i8);
    style.spacing.indent = 12.0;
    style.spacing.interact_size = egui::vec2(40.0, 22.0);
    style.spacing.slider_width = 110.0;

    let mut visuals = match mode {
        ThemeMode::Dark => Visuals::dark(),
        ThemeMode::Light => Visuals::light(),
    };
    visuals.panel_fill = p.panel;
    visuals.window_fill = p.surface;
    visuals.extreme_bg_color = p.canvas;
    visuals.faint_bg_color = p.surface;
    visuals.window_corner_radius = cr;
    visuals.menu_corner_radius = cr;
    visuals.window_stroke = Stroke::new(BORDER_WIDTH, p.border);
    visuals.window_shadow = egui::epaint::Shadow::NONE;
    visuals.popup_shadow = egui::epaint::Shadow::NONE;
    visuals.selection.bg_fill = p.selection_bg;
    visuals.selection.stroke = Stroke::new(BORDER_WIDTH, p.accent);
    visuals.hyperlink_color = p.accent;
    visuals.override_text_color = Some(p.text);

    visuals.widgets.noninteractive.bg_fill = p.panel;
    visuals.widgets.noninteractive.bg_stroke = Stroke::new(BORDER_WIDTH, p.border);
    visuals.widgets.noninteractive.fg_stroke = Stroke::new(1.0, p.text);
    visuals.widgets.noninteractive.corner_radius = cr;

    visuals.widgets.inactive.bg_fill = p.surface;
    visuals.widgets.inactive.weak_bg_fill = p.surface;
    visuals.widgets.inactive.bg_stroke = Stroke::new(BORDER_WIDTH, p.border);
    visuals.widgets.inactive.fg_stroke = Stroke::new(1.0, p.text);
    visuals.widgets.inactive.corner_radius = cr;

    visuals.widgets.hovered.bg_fill = p.elevated;
    visuals.widgets.hovered.weak_bg_fill = p.elevated;
    visuals.widgets.hovered.bg_stroke = Stroke::new(BORDER_WIDTH, p.accent);
    visuals.widgets.hovered.fg_stroke = Stroke::new(1.0, p.text);
    visuals.widgets.hovered.corner_radius = cr;

    visuals.widgets.active.bg_fill = p.selection_bg;
    visuals.widgets.active.weak_bg_fill = p.selection_bg;
    visuals.widgets.active.bg_stroke = Stroke::new(BORDER_WIDTH, p.accent);
    visuals.widgets.active.fg_stroke = Stroke::new(1.0, p.text);
    visuals.widgets.active.corner_radius = cr;

    visuals.widgets.open.bg_fill = p.elevated;
    visuals.widgets.open.bg_stroke = Stroke::new(BORDER_WIDTH, p.border);
    visuals.widgets.open.fg_stroke = Stroke::new(1.0, p.text);
    visuals.widgets.open.corner_radius = cr;

    style.visuals = visuals;
    ctx.set_global_style(style);
}
