//! Reusable UI widgets built exclusively from `theme.rs` tokens.

use egui::{Color32, CornerRadius, Rect, Response, Sense, Stroke, Ui, Vec2};

use super::theme::{BORDER_WIDTH, Palette, RADIUS, SPACE_SM, SPACE_XS};

/// Hairline-separated section title in sentence case.
pub fn section_header(ui: &mut Ui, palette: Palette, title: &str) {
    ui.add_space(SPACE_SM);
    ui.label(egui::RichText::new(title).strong().color(palette.text));
    let rect = ui.allocate_space(Vec2::new(ui.available_width(), 1.0)).1;
    ui.painter()
        .hline(rect.x_range(), rect.center().y, Stroke::new(BORDER_WIDTH, palette.border));
    ui.add_space(SPACE_XS);
}

/// Two-column property row: label on left, control on right.
pub fn property_row(ui: &mut Ui, palette: Palette, label: &str, add_value: impl FnOnce(&mut Ui)) {
    ui.horizontal(|ui| {
        ui.allocate_ui_with_layout(
            Vec2::new(92.0, 20.0),
            egui::Layout::left_to_right(egui::Align::Center),
            |ui| {
                ui.label(egui::RichText::new(label).color(palette.text_muted));
            },
        );
        ui.with_layout(egui::Layout::left_to_right(egui::Align::Center), add_value);
    });
}

/// Slider paired with a typed numeric DragValue showing its unit.
pub fn labeled_slider(
    ui: &mut Ui,
    palette: Palette,
    label: &str,
    value: &mut f32,
    range: std::ops::RangeInclusive<f32>,
    unit: &str,
) -> Response {
    let mut changed_resp = None;
    ui.horizontal(|ui| {
        ui.allocate_ui_with_layout(
            Vec2::new(72.0, 20.0),
            egui::Layout::left_to_right(egui::Align::Center),
            |ui| {
                ui.label(egui::RichText::new(label).color(palette.text_muted));
            },
        );
        let slider = ui.add(
            egui::Slider::new(value, range.clone())
                .show_value(false)
                .trailing_fill(false),
        );
        let suffix = if unit.is_empty() {
            String::new()
        } else {
            format!(" {unit}")
        };
        let drag = ui.add(
            egui::DragValue::new(value)
                .range(range)
                .speed(0.01)
                .max_decimals(2)
                .suffix(suffix),
        );
        changed_resp = Some(slider.union(drag));
    });
    changed_resp.expect("slider response")
}

/// Flat swatch chip with 1 px border and accent ring when selected.
pub fn color_swatch(
    ui: &mut Ui,
    palette: Palette,
    linear_rgb: [f32; 3],
    selected: bool,
    tooltip: &str,
) -> Response {
    let size = Vec2::splat(22.0);
    let (rect, resp) = ui.allocate_exact_size(size, Sense::click());
    if ui.is_rect_visible(rect) {
        let color = linear_rgb_to_color32(linear_rgb);
        let border = if selected {
            Stroke::new(1.5, palette.accent)
        } else if resp.hovered() {
            Stroke::new(BORDER_WIDTH, palette.text_muted)
        } else {
            Stroke::new(BORDER_WIDTH, palette.border)
        };
        ui.painter()
            .rect(rect, CornerRadius::same(RADIUS), color, border, egui::StrokeKind::Inside);
    }
    resp.on_hover_text(tooltip)
}

/// Minimal corner orientation triad painted over the 3D viewport (cyan for Z axis).
pub fn draw_orientation_gizmo(ui: &mut Ui, viewport_rect: Rect, yaw: f32, pitch: f32) {
    let center = egui::pos2(viewport_rect.right() - 34.0, viewport_rect.top() + 34.0);
    let radius = 20.0;
    let cy = yaw.cos();
    let sy = yaw.sin();
    let cp = pitch.cos();
    let sp = pitch.sin();

    let project = |v: glam::Vec3| -> egui::Pos2 {
        // Rotate world vector into camera view space (yaw around Y, pitch around X).
        let rx = cy * v.x - sy * v.z;
        let rz = sy * v.x + cy * v.z;
        let ry = cp * v.y - sp * rz;
        egui::pos2(center.x + rx * radius, center.y - ry * radius)
    };

    let axes = [
        (glam::Vec3::X, Color32::from_rgb(0xC9, 0x6A, 0x6A), "X"),
        (glam::Vec3::Y, Color32::from_rgb(0x6D, 0xB8, 0x7A), "Y"),
        (glam::Vec3::Z, super::theme::GIZMO_CYAN, "Z"),
    ];
    let painter = ui.painter();
    for (dir, col, label) in axes {
        let tip = project(dir);
        painter.line_segment([center, tip], Stroke::new(1.5, col));
        painter.text(
            project(dir * 1.38),
            egui::Align2::CENTER_CENTER,
            label,
            egui::FontId::monospace(10.0),
            col,
        );
    }
}

fn linear_rgb_to_color32(rgb: [f32; 3]) -> Color32 {
    let enc = |c: f32| -> u8 {
        let c = c.clamp(0.0, 1.0);
        let s = if c <= 0.003_130_8 {
            c * 12.92
        } else {
            1.055 * c.powf(1.0 / 2.4) - 0.055
        };
        (s * 255.0).round().clamp(0.0, 255.0) as u8
    };
    Color32::from_rgb(enc(rgb[0]), enc(rgb[1]), enc(rgb[2]))
}
