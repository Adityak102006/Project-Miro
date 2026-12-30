//! Orbit camera with damped smoothing and bounds framing.

use glam::{Mat4, Vec3};

use crate::BoundsMm;

#[derive(Debug, Clone, PartialEq)]
pub struct CameraState {
    pub yaw: f32,
    pub pitch: f32,
    pub distance: f32,
    pub target: Vec3,
    pub fov_y_deg: f32,

    pub goal_yaw: f32,
    pub goal_pitch: f32,
    pub goal_distance: f32,
    pub goal_target: Vec3,

    pub auto_rotate: bool,
    pub auto_rotate_speed_deg_s: f32,
}

impl Default for CameraState {
    fn default() -> Self {
        let yaw = 0.62;
        let pitch = 0.42;
        let distance = 58.0;
        let target = Vec3::new(0.0, 12.0, 0.0);
        Self {
            yaw,
            pitch,
            distance,
            target,
            fov_y_deg: 34.0,
            goal_yaw: yaw,
            goal_pitch: pitch,
            goal_distance: distance,
            goal_target: target,
            auto_rotate: false,
            auto_rotate_speed_deg_s: 18.0,
        }
    }
}

impl CameraState {
    pub fn eye(&self) -> Vec3 {
        let cp = self.pitch.cos();
        let sp = self.pitch.sin();
        let cy = self.yaw.cos();
        let sy = self.yaw.sin();
        self.target + Vec3::new(cp * sy, sp, cp * cy) * self.distance
    }

    pub fn view_matrix(&self) -> Mat4 {
        glam::camera::rh::view::look_at_mat4(self.eye(), self.target, Vec3::Y)
    }

    pub fn proj_matrix(&self, aspect: f32) -> Mat4 {
        let safe_aspect = aspect.max(0.05);
        let near = (self.distance * 0.01).clamp(0.1, 2.0);
        let far = (self.distance * 25.0).max(400.0);
        glam::camera::rh::proj::directx::perspective(
            self.fov_y_deg.to_radians(),
            safe_aspect,
            near,
            far,
        )
    }

    pub fn view_proj(&self, aspect: f32) -> Mat4 {
        self.proj_matrix(aspect) * self.view_matrix()
    }

    /// Project a world-space point into normalized `[0, 1]` viewport coordinates
    /// (top-left origin, matching egui). Returns `None` if behind the camera.
    pub fn world_to_viewport(&self, aspect: f32, world_pos: Vec3) -> Option<[f32; 2]> {
        let clip = self.view_proj(aspect) * world_pos.extend(1.0);
        if clip.w <= 1e-4 {
            return None;
        }
        let ndc = clip.truncate() / clip.w;
        if ndc.z < 0.0 || ndc.z > 1.0 {
            return None;
        }
        Some([(ndc.x + 1.0) * 0.5, (1.0 - ndc.y) * 0.5])
    }

    pub fn orbit(&mut self, dx: f32, dy: f32) {
        self.goal_yaw -= dx * 0.008;
        self.goal_pitch = (self.goal_pitch + dy * 0.008).clamp(-1.42, 1.48);
    }

    pub fn pan(&mut self, dx: f32, dy: f32) {
        let forward = (self.target - self.eye()).normalize_or_zero();
        let right = forward.cross(Vec3::Y).normalize_or_zero();
        let up = right.cross(forward).normalize_or_zero();
        let scale = self.distance * 0.0014;
        self.goal_target += (-right * dx + up * dy) * scale;
    }

    pub fn zoom(&mut self, scroll_delta: f32) {
        let factor = (-scroll_delta * 0.11).exp();
        self.goal_distance = (self.goal_distance * factor).clamp(8.0, 260.0);
    }

    pub fn focus_bounds(&mut self, bounds: BoundsMm, instant: bool) {
        let size = bounds.size();
        let radius = size.length() * 0.5;
        let half_fov = (self.fov_y_deg * 0.5).to_radians();
        let dist = (radius / half_fov.sin()).max(20.0) * 1.18;
        self.goal_target = bounds.center();
        self.goal_distance = dist.clamp(12.0, 240.0);
        self.goal_yaw = 0.56;
        self.goal_pitch = 0.36;
        if instant {
            self.snap_to_goal();
        }
    }

    pub fn snap_to_goal(&mut self) {
        self.yaw = self.goal_yaw;
        self.pitch = self.goal_pitch;
        self.distance = self.goal_distance;
        self.target = self.goal_target;
    }

    /// Advance damping and turntable auto-rotation. Returns `true` if the camera moved.
    pub fn tick(&mut self, dt_sec: f32, reduced_motion: bool) -> bool {
        let dt = dt_sec.clamp(0.0, 0.1);
        let mut moving = false;

        if self.auto_rotate && dt > 0.0 {
            self.goal_yaw += self.auto_rotate_speed_deg_s.to_radians() * dt;
            moving = true;
        }

        if reduced_motion {
            if self.yaw != self.goal_yaw
                || self.pitch != self.goal_pitch
                || self.distance != self.goal_distance
                || self.target != self.goal_target
            {
                self.snap_to_goal();
                moving = true;
            }
            return moving;
        }

        let alpha = 1.0 - (-12.0 * dt).exp();
        let dy = self.goal_yaw - self.yaw;
        let dp = self.goal_pitch - self.pitch;
        let dd = self.goal_distance - self.distance;
        let dtgt = self.goal_target - self.target;

        if dy.abs() > 1e-4 || dp.abs() > 1e-4 || dd.abs() > 1e-3 || dtgt.length_squared() > 1e-5 {
            self.yaw += dy * alpha;
            self.pitch += dp * alpha;
            self.distance += dd * alpha;
            self.target += dtgt * alpha;
            moving = true;
        } else {
            self.snap_to_goal();
        }
        moving
    }
}
