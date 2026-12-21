//! Drawn effects of the wallet: the half-tone sphere of the Vearl mark (alive: light that circles, a slow wave, dots that rise towards the
//! pointer), a rotating arc for waiting, shimmering placeholders, a check mark that draws itself, a burst of dots, a progress ring.
use crate::anim::{ease_out, lerp, mix, noise};
use crate::theme::{self as t};
use eframe::egui::{self, pos2, vec2, Color32, Painter, Pos2, Response, Sense, Shape, Stroke, Ui};
use std::f32::consts::TAU;

/// The nacre gradient at `u` in 0..1.
pub fn nacre(u: f32) -> Color32 {
    let u = u.clamp(0.0, 1.0);
    if u < 0.5 {
        mix(t::MINT, t::LAV, u * 2.0)
    } else {
        mix(t::LAV, t::ROSE, (u - 0.5) * 2.0)
    }
}

/// One round dot as a small triangle fan in a mesh (much cheaper than a tessellated circle shape, and the sphere has over a thousand).
fn add_dot(mesh: &mut egui::epaint::Mesh, c: Pos2, r: f32, col: Color32) {
    // a solid disc plus a one-pixel feathered edge (a ring that fades out): smooth dots at any size
    let n: u32 = if r < 2.2 { 8 } else if r < 4.5 { 12 } else { 16 };
    let base = mesh.vertices.len() as u32;
    let clear = Color32::from_rgba_premultiplied(0, 0, 0, 0);
    mesh.colored_vertex(c, col);
    for i in 0..n {
        let a = i as f32 / n as f32 * TAU;
        mesh.colored_vertex(c + vec2(a.cos(), a.sin()) * (r - 0.35).max(0.1), col);
    }
    for i in 0..n {
        let a = i as f32 / n as f32 * TAU;
        mesh.colored_vertex(c + vec2(a.cos(), a.sin()) * (r + 0.75), clear);
    }
    for i in 0..n {
        let (a, b) = (base + 1 + i, base + 1 + (i + 1) % n);
        mesh.add_triangle(base, a, b);
        let (oa, ob) = (base + 1 + n + i, base + 1 + n + (i + 1) % n);
        mesh.add_triangle(a, oa, ob);
        mesh.add_triangle(a, ob, b);
    }
}

/// The orb of the site: dots laid on a sphere along a golden spiral, big and bright where the sphere faces us, small and faint towards the
/// edge, in the nacre gradient, turning slowly. Dots near `pointer` swell. `step` is the rough distance between two dots in a flat
/// grid of the same radius (it only sets how many dots there are). `opacity` 0..1; `now` is the time in seconds.
pub fn sphere(p: &Painter, center: Pos2, radius: f32, step: f32, opacity: f32, now: f64, pointer: Option<Pos2>) {
    let n = ((0.85 * TAU * (radius / step).powi(2)) as usize).clamp(160, 3000);
    let gold = std::f32::consts::PI * (3.0 - 5f32.sqrt());
    let (spin, tilt) = (0.55 + now as f32 * 0.16, -0.38f32);
    let (cs, ss, ct, st) = (spin.cos(), spin.sin(), tilt.cos(), tilt.sin());
    let spacing = radius * (TAU / n as f32).sqrt();
    let mut pts: Vec<(f32, f32, f32, f32)> = Vec::with_capacity(n / 2 + 8); // x, y, depth, colour position
    for i in 0..n {
        let y = 1.0 - 2.0 * (i as f32 + 0.5) / n as f32;
        let r = (1.0 - y * y).sqrt();
        let th = i as f32 * gold;
        let (px, pz) = (th.cos() * r, th.sin() * r);
        let x1 = px * cs + pz * ss;
        let z1 = -px * ss + pz * cs;
        let qy = y * ct - z1 * st;
        let qz = y * st + z1 * ct;
        if qz < -0.02 {
            continue;
        }
        let u = 0.5 + 0.5 * (pz.atan2(px) + y * 2.6 + 0.8).sin();
        pts.push((x1, qy, qz.max(0.0), u));
    }
    pts.sort_by(|a, b| a.2.total_cmp(&b.2));
    let mut mesh = egui::epaint::Mesh::default();
    for (x, y, d, u) in pts {
        let pos = center + vec2(x, y) * radius;
        let mut r = spacing * (0.13 + 0.43 * d.powf(1.4));
        let mut boost = 0.0;
        if let Some(m) = pointer {
            let dist = (m - pos).length();
            boost = (1.0 - dist / 120.0).clamp(0.0, 1.0);
            boost = boost * boost * (3.0 - 2.0 * boost);
            r += spacing * 0.22 * boost;
        }
        if r < 0.55 {
            continue;
        }
        let col = mix(mix(nacre(u), Color32::WHITE, 0.26 * d.powf(2.4)), t::MINT_HOVER, boost * 0.6);
        let alpha = (opacity * 255.0 * (0.30 + 0.70 * d.powf(0.9)) + boost * 60.0).clamp(0.0, 255.0) as u8;
        add_dot(&mut mesh, pos, r, t::alpha(col, alpha));
    }
    p.add(Shape::mesh(mesh));
}

/// A nacre arc that turns: waiting, working.
pub fn spinner(ui: &mut Ui, size: f32) -> Response {
    let (rect, resp) = ui.allocate_exact_size(vec2(size, size), Sense::hover());
    spinner_at(ui.painter(), rect.center(), size * 0.38, size * 0.085, crate::anim::time(ui.ctx()));
    ui.ctx().request_repaint();
    resp
}

/// The dots of the arc: `radius` of the circle they turn on, `dot` the radius of the biggest dot.
pub fn spinner_at(p: &Painter, c: Pos2, radius: f32, dot: f32, now: f64) {
    let a0 = now as f32 * 4.6;
    for k in 0..26 {
        let ang = a0 - k as f32 * 0.115;
        let f = 1.0 - k as f32 / 26.0;
        p.circle_filled(c + vec2(ang.cos(), ang.sin()) * radius, dot * (0.45 + 0.55 * f), t::alpha(nacre(1.0 - f), (255.0 * f * f) as u8));
    }
}

/// A placeholder bar that shimmers while the real content loads.
pub fn skeleton(ui: &mut Ui, w: f32, h: f32) {
    let (rect, _) = ui.allocate_exact_size(vec2(w, h), Sense::hover());
    let now = crate::anim::time(ui.ctx()) as f32;
    let p = ui.painter().with_clip_rect(rect);
    p.rect_filled(rect, t::cr(rect.height().min(14.0) / 2.0), t::alpha(t::LINE2, 90));
    let x = rect.left() + ((now * 0.7) % 1.7 - 0.35) * rect.width();
    let band = rect.width() * 0.35;
    let mut mesh = egui::epaint::Mesh::default();
    let (c0, c1) = (t::alpha(t::MINT, 0), t::alpha(t::MINT, 38));
    for (i, (dx, c)) in [(0.0, c0), (band * 0.5, c1), (band, c0)].into_iter().enumerate() {
        mesh.colored_vertex(pos2(x + dx, rect.top()), c);
        mesh.colored_vertex(pos2(x + dx, rect.bottom()), c);
        if i > 0 {
            let k = (i as u32 - 1) * 2;
            mesh.add_triangle(k, k + 1, k + 2);
            mesh.add_triangle(k + 1, k + 3, k + 2);
        }
    }
    p.add(Shape::mesh(mesh));
    ui.ctx().request_repaint();
}

/// A check mark that draws itself as `prog` goes 0 -> 1.
pub fn check(p: &Painter, center: Pos2, size: f32, prog: f32, color: Color32, width: f32) {
    let k = size / 2.0;
    let (a, b, c) = (center + vec2(-k, 0.05 * k), center + vec2(-0.30 * k, 0.72 * k), center + vec2(k, -0.62 * k));
    let (l1, l2) = ((b - a).length(), (c - b).length());
    let total = (l1 + l2) * prog.clamp(0.0, 1.0);
    let s = Stroke::new(width, color);
    if total > 0.0 {
        let e1 = a + (b - a) * (total.min(l1) / l1);
        p.line_segment([a, e1], s);
        p.circle_filled(a, width / 2.0, color);
        if total > l1 {
            let e2 = b + (c - b) * ((total - l1) / l2);
            p.line_segment([b, e2], s);
            p.circle_filled(e2, width / 2.0, color);
        }
    }
}

/// A ring of `frac` (0..1) filled with the nacre gradient, over a faint track. Starts at the top.
pub fn ring(p: &Painter, center: Pos2, radius: f32, width: f32, frac: f32) {
    let steps = 120;
    for i in 0..steps {
        let a0 = -TAU / 4.0 + TAU * i as f32 / steps as f32;
        let a1 = -TAU / 4.0 + TAU * (i as f32 + 1.05) / steps as f32;
        let s = |a: f32| center + vec2(a.cos(), a.sin()) * radius;
        let on = (i as f32 + 0.5) / steps as f32 <= frac;
        p.line_segment([s(a0), s(a1)], Stroke::new(width, if on { nacre(i as f32 / steps as f32) } else { t::alpha(t::LINE2, 140) }));
    }
}

/// A burst of dots flying out of `origin`, `secs` after it started. Gone after about 1.8 seconds.
pub fn burst(p: &Painter, origin: Pos2, secs: f32) {
    const LIFE: f32 = 1.8;
    if !(0.0..LIFE).contains(&secs) {
        return;
    }
    for i in 0..90u64 {
        let ang = noise(i, 1, 0) * TAU;
        let speed = lerp(90.0, 340.0, noise(i, 2, 0));
        let life = lerp(0.9, LIFE, noise(i, 3, 0));
        if secs > life {
            continue;
        }
        let f = secs / life;
        let travel = ease_out(f) * speed;
        let pos = origin + vec2(ang.cos(), ang.sin()) * travel + vec2(0.0, 60.0 * f * f);
        let r = lerp(1.4, 4.2, noise(i, 4, 0)) * (1.0 - f * 0.7);
        p.circle_filled(pos, r, t::alpha(nacre(noise(i, 5, 0)), (255.0 * (1.0 - f * f)) as u8));
    }
}

/// A soft glow behind a point (a round halo in the nacre colours).
pub fn halo(p: &Painter, center: Pos2, radius: f32, strength: f32, now: f64) {
    for k in (1..=6).rev() {
        let f = k as f32 / 6.0;
        let wobble = 1.0 + 0.04 * (now as f32 * 1.4 + k as f32).sin();
        p.circle_filled(center, radius * f * wobble, t::alpha(nacre(0.5 + 0.5 * (now as f32 * 0.3 + f).sin()), (strength * 255.0 * (1.0 - f) * 0.35) as u8));
    }
}

/// The connection dot: it sends out a ring every four seconds, and the screen is only redrawn while the ring moves.
pub fn pulse_dot_timed(ctx: &egui::Context, p: &Painter, center: Pos2, color: Color32) {
    let now = crate::anim::fx_time(ctx);
    let ph = (now % 4.0) as f32;
    p.circle_filled(center, 3.5, color);
    if crate::anim::reduced() {
        return;
    }
    if ph < 1.2 {
        let k = ph / 1.2;
        p.circle_filled(center, 3.5 + 5.5 * k, t::alpha(color, (70.0 * (1.0 - k)) as u8));
        ctx.request_repaint();
    } else {
        ctx.request_repaint_after(std::time::Duration::from_secs_f64(4.0 - ph as f64 + 0.02));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_gradient_runs_mint_lavender_rose() {
        assert_eq!(nacre(0.0), t::MINT);
        assert_eq!(nacre(0.5), t::LAV);
        assert_eq!(nacre(1.0), t::ROSE);
        assert_eq!(nacre(-5.0), t::MINT);
    }
}
