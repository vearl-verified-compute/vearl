//! The look of the Testnet 2 site (vearl.org): pure black, soft grey cards with round corners, pill buttons (white fill, or a thin outline),
//! very tight bold type with an italic serif word, small mono capitals for the labels, and the mint -> lavender -> rose "nacre" gradient
//! used sparingly (the orb, the glows).
use crate::anim;
use eframe::egui::{
    self, epaint::Mesh, pos2, vec2, Color32, CornerRadius, FontData, FontDefinitions, FontFamily, FontId, Margin, Pos2, Rect, Response, RichText, Sense, Shape,
    Stroke, StrokeKind, Ui,
};
use std::sync::Arc;

// colours of t2.css (:root)
pub const BG: Color32 = Color32::from_rgb(0x00, 0x00, 0x00);
pub const BG2: Color32 = Color32::from_rgb(0x0a, 0x0a, 0x0b); // fields, the navigation
pub const PANEL: Color32 = Color32::from_rgb(0x11, 0x11, 0x13); // cards
pub const PANEL2: Color32 = Color32::from_rgb(0x1a, 0x1a, 0x1d); // the selected tab, raised parts
pub const LINE: Color32 = Color32::from_rgb(0x1f, 0x1f, 0x22);
pub const LINE2: Color32 = Color32::from_rgb(0x2a, 0x2a, 0x2d);
pub const INK: Color32 = Color32::from_rgb(0xf5, 0xf5, 0xf7);
pub const INK2: Color32 = Color32::from_rgb(0xa1, 0xa1, 0xa6);
pub const MUTE: Color32 = Color32::from_rgb(0x86, 0x86, 0x8b);
pub const DIM: Color32 = Color32::from_rgb(0x6e, 0x6e, 0x73);
pub const MINT: Color32 = Color32::from_rgb(0x9f, 0xf0, 0xe2);
pub const MINT_HOVER: Color32 = Color32::from_rgb(0xc8, 0xff, 0xf5);
pub const LAV: Color32 = Color32::from_rgb(0xb9, 0xa6, 0xff);
pub const ROSE: Color32 = Color32::from_rgb(0xf4, 0xbc, 0xd6);
pub const ACCENT_INK: Color32 = Color32::from_rgb(0x00, 0x00, 0x00); // text on a white or mint fill
pub const OK: Color32 = Color32::from_rgb(0x7e, 0xe0, 0xa2);
pub const WARN: Color32 = Color32::from_rgb(0xf0, 0xc6, 0x74);
pub const BAD: Color32 = Color32::from_rgb(0xff, 0x7b, 0x7b);
pub const SERIF_INK: Color32 = Color32::from_rgb(0xcd, 0xc3, 0xff);

// corners: cards are big and round, fields a little less, buttons and tabs are pills
pub const R_CARD: f32 = 24.0;
pub const R_FIELD: f32 = 12.0;

pub fn cr(r: f32) -> CornerRadius {
    CornerRadius::same(r.round().clamp(0.0, 255.0) as u8)
}

pub fn alpha(c: Color32, a: u8) -> Color32 {
    Color32::from_rgba_unmultiplied(c.r(), c.g(), c.b(), a)
}

fn named(n: &str) -> FontFamily {
    FontFamily::Name(n.into())
}
pub fn sans(size: f32) -> FontId {
    FontId::new(size, named("sans"))
}
pub fn sans_medium(size: f32) -> FontId {
    FontId::new(size, named("sans-medium"))
}
pub fn sans_semibold(size: f32) -> FontId {
    FontId::new(size, named("sans-semibold"))
}
pub fn serif_italic(size: f32) -> FontId {
    FontId::new(size, named("serif-italic"))
}
pub fn mono(size: f32) -> FontId {
    FontId::new(size, named("mono"))
}
pub fn mono_medium(size: f32) -> FontId {
    FontId::new(size, named("mono-medium"))
}
pub fn mono_semibold(size: f32) -> FontId {
    FontId::new(size, named("mono-semibold"))
}

pub fn install(ctx: &egui::Context) {
    let mut fonts = FontDefinitions::empty();
    let list: [(&str, &[u8]); 8] = [
        ("sans", include_bytes!("../assets/fonts/InstrumentSans-regular.ttf")),
        ("sans-medium", include_bytes!("../assets/fonts/InstrumentSans-medium.ttf")),
        ("sans-semibold", include_bytes!("../assets/fonts/InstrumentSans-semibold.ttf")),
        ("serif", include_bytes!("../assets/fonts/InstrumentSerif-regular.ttf")),
        ("serif-italic", include_bytes!("../assets/fonts/InstrumentSerif-italic.ttf")),
        ("mono", include_bytes!("../assets/fonts/IBMPlexMono-regular.ttf")),
        ("mono-medium", include_bytes!("../assets/fonts/IBMPlexMono-medium.ttf")),
        ("mono-semibold", include_bytes!("../assets/fonts/IBMPlexMono-semibold.ttf")),
    ];
    for (name, bytes) in list {
        fonts.font_data.insert(name.to_string(), Arc::new(FontData::from_static(bytes)));
        // every family falls back to the regular sans for the few characters a face does not have
        fonts.families.insert(named(name), if name == "sans" { vec![name.to_string()] } else { vec![name.to_string(), "sans".to_string()] });
    }
    fonts.families.insert(FontFamily::Proportional, vec!["sans".into()]);
    fonts.families.insert(FontFamily::Monospace, vec!["mono".into(), "sans".into()]);
    ctx.set_fonts(fonts);

    ctx.set_theme(egui::ThemePreference::Dark);
    ctx.all_styles_mut(|s| {
        use egui::TextStyle::*;
        s.text_styles.insert(Heading, sans_semibold(28.0));
        s.text_styles.insert(Body, sans(15.0));
        s.text_styles.insert(Button, sans_medium(14.5));
        s.text_styles.insert(Small, sans(12.5));
        s.text_styles.insert(Monospace, mono(13.5));
        let v = &mut s.visuals;
        v.dark_mode = true;
        v.override_text_color = None;
        v.panel_fill = BG;
        v.window_fill = PANEL;
        v.extreme_bg_color = BG2; // fields
        v.faint_bg_color = BG2;
        v.code_bg_color = BG2;
        v.window_stroke = Stroke::new(1.0, LINE2);
        v.window_corner_radius = cr(R_CARD + 2.0);
        v.menu_corner_radius = cr(14.0);
        v.window_shadow = egui::epaint::Shadow { offset: [0, 24], blur: 64, spread: 0, color: Color32::from_black_alpha(230) };
        v.popup_shadow = v.window_shadow;
        v.hyperlink_color = MINT;
        v.selection.bg_fill = alpha(LAV, 100);
        v.selection.stroke = Stroke::new(1.0, MINT);
        v.text_cursor.stroke = Stroke::new(1.5, MINT);
        v.widgets.noninteractive.bg_fill = PANEL;
        v.widgets.noninteractive.bg_stroke = Stroke::new(1.0, LINE);
        v.widgets.noninteractive.fg_stroke = Stroke::new(1.0, INK2);
        for w in [&mut v.widgets.noninteractive, &mut v.widgets.inactive, &mut v.widgets.hovered, &mut v.widgets.active, &mut v.widgets.open] {
            w.corner_radius = cr(R_FIELD);
        }
        v.widgets.inactive.bg_fill = BG2;
        v.widgets.inactive.weak_bg_fill = BG2;
        v.widgets.inactive.bg_stroke = Stroke::new(1.0, LINE2);
        v.widgets.inactive.fg_stroke = Stroke::new(1.0, INK);
        v.widgets.hovered.bg_fill = BG2;
        v.widgets.hovered.weak_bg_fill = BG2;
        v.widgets.hovered.bg_stroke = Stroke::new(1.0, DIM);
        v.widgets.hovered.fg_stroke = Stroke::new(1.0, INK);
        v.widgets.active.bg_fill = BG2;
        v.widgets.active.weak_bg_fill = BG2;
        v.widgets.active.bg_stroke = Stroke::new(1.0, MINT);
        v.widgets.active.fg_stroke = Stroke::new(1.0, MINT);
        v.widgets.open.bg_fill = BG2;
        v.widgets.open.bg_stroke = Stroke::new(1.0, MINT);
        s.spacing.item_spacing = vec2(10.0, 10.0);
        s.spacing.button_padding = vec2(16.0, 10.0);
        s.spacing.interact_size.y = 40.0;
        s.spacing.scroll.bar_width = 8.0;
        s.spacing.scroll.floating = true;
        s.spacing.window_margin = Margin::same(28);
        s.interaction.selectable_labels = true;
    });
}

// ------------------------------------------------------------------------------------------------ text

/// Mono capitals with wide letter spacing (the eyebrows and the buttons of the site), drawn glyph by glyph.
pub fn tracked_width(ctx: &egui::Context, text: &str, font: &FontId, tracking: f32) -> f32 {
    ctx.fonts_mut(|f| text.chars().map(|c| f.glyph_width(font, c) + tracking).sum::<f32>()) - if text.is_empty() { 0.0 } else { tracking }
}

pub fn paint_tracked(painter: &egui::Painter, pos: Pos2, text: &str, font: &FontId, color: Color32, tracking: f32) -> f32 {
    let mut x = pos.x;
    for c in text.chars() {
        let g = painter.layout_no_wrap(c.to_string(), font.clone(), color);
        let w = g.size().x;
        painter.galley(Pos2::new(x, pos.y), g, color);
        x += w + tracking;
    }
    x - pos.x - tracking
}

pub fn tracked(ui: &mut Ui, text: &str, font: FontId, color: Color32, tracking: f32) -> Response {
    let w = tracked_width(ui.ctx(), text, &font, tracking);
    let h = font.size * 1.35;
    let (rect, resp) = ui.allocate_exact_size(vec2(w, h), Sense::hover());
    paint_tracked(ui.painter(), rect.min, text, &font, color, tracking);
    resp
}

/// "01  BALANCE": the small mint label above every section of the site.
pub fn eyebrow(ui: &mut Ui, n: Option<&str>, text: &str) {
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 14.0;
        if let Some(n) = n {
            tracked(ui, n, mono_medium(11.5), DIM, 1.8);
        }
        tracked(ui, &text.to_uppercase(), mono_medium(11.5), MINT, 1.8);
    });
}

/// A small label above a field or a figure: mono capitals, muted.
pub fn label(ui: &mut Ui, text: &str) {
    tracked(ui, &text.to_uppercase(), mono_medium(10.5), MUTE, 1.5);
}

pub fn body(ui: &mut Ui, text: &str) {
    ui.add(egui::Label::new(RichText::new(text).font(sans(15.0)).color(INK2)).wrap());
}

pub fn muted(ui: &mut Ui, text: &str) {
    ui.add(egui::Label::new(RichText::new(text).font(sans(13.5)).color(MUTE)).wrap());
}

/// A headline with an italic serif part, like the site headings: ("Your keys, ", "on your machine.")
pub fn headline(ui: &mut Ui, plain: &str, accent: &str, size: f32) {
    let mut job = egui::text::LayoutJob::default();
    job.wrap.max_width = ui.available_width();
    job.append(plain, 0.0, egui::TextFormat { font_id: sans_semibold(size), color: INK, ..Default::default() });
    job.append(accent, 0.0, egui::TextFormat { font_id: serif_italic(size * 1.12), color: SERIF_INK, ..Default::default() });
    ui.add(egui::Label::new(job).wrap());
}

// ------------------------------------------------------------------------------------------------ rounded shapes

/// The outline of a rounded rectangle, once round (`seg` points per corner).
fn rr_points(rect: Rect, r: f32, seg: usize) -> Vec<Pos2> {
    let r = r.min(rect.width() / 2.0).min(rect.height() / 2.0).max(0.0);
    let corners = [
        (rect.right() - r, rect.top() + r, -std::f32::consts::FRAC_PI_2),
        (rect.right() - r, rect.bottom() - r, 0.0),
        (rect.left() + r, rect.bottom() - r, std::f32::consts::FRAC_PI_2),
        (rect.left() + r, rect.top() + r, std::f32::consts::PI),
    ];
    let mut v = Vec::with_capacity(4 * (seg + 1));
    for (cx, cy, a0) in corners {
        for i in 0..=seg {
            let a = a0 + std::f32::consts::FRAC_PI_2 * i as f32 / seg as f32;
            v.push(pos2(cx + r * a.cos(), cy + r * a.sin()));
        }
    }
    v
}

/// A rounded rectangle filled with a colour that depends on the position (a gradient of any shape): rings of vertices shrink towards
/// the centre, and a one-pixel transparent ring outside smooths the edge.
pub fn rounded_gradient(rect: Rect, r: f32, color_at: impl Fn(Pos2) -> Color32) -> Shape {
    const SEG: usize = 8;
    const RINGS: usize = 7;
    let n = 4 * (SEG + 1);
    let mut mesh = Mesh::default();
    let c = rect.center();
    // ring 0: the feather (one pixel out, transparent), ring 1: the edge, then the inner rings
    for k in 0..=RINGS + 1 {
        let (rr, shrink) = if k == 0 { (rect.expand(1.0), 0.0) } else { (rect, (k - 1) as f32 / RINGS as f32) };
        let sz = rr.size() * (1.0 - shrink);
        let ring = Rect::from_center_size(c, sz);
        let rad = if k == 0 { r + 1.0 } else { r * (1.0 - shrink) };
        for p in rr_points(ring, rad, SEG) {
            let col = if k == 0 { Color32::TRANSPARENT } else { color_at(p) };
            mesh.colored_vertex(p, col);
        }
    }
    for k in 0..=RINGS {
        let (a, b) = ((k * n) as u32, ((k + 1) * n) as u32);
        for i in 0..n as u32 {
            let j = (i + 1) % n as u32;
            mesh.add_triangle(a + i, a + j, b + i);
            mesh.add_triangle(a + j, b + j, b + i);
        }
    }
    Shape::mesh(mesh)
}

/// The glow of a lavender card of the site (`radial-gradient(120% 90% at 100% 0%, #2b2347, #121022 48%, #0a0a0b)`), with a hint of mint low left.
fn glow_color(rect: Rect, p: Pos2) -> Color32 {
    let u = ((p.x - rect.left()) / rect.width().max(1.0), (p.y - rect.top()) / rect.height().max(1.0));
    let stops = [(0.0, (0x2b, 0x23, 0x47)), (0.48, (0x12, 0x10, 0x22)), (1.0, (0x0a, 0x0a, 0x0b))];
    // the card is wide: measure the distance in units of its height so the glow stays round
    let aspect = (rect.width() / rect.height().max(1.0)).max(1.0);
    let d = (((1.0 - u.0) * aspect * 0.55).powi(2) + (u.1 / 0.9).powi(2)).sqrt().clamp(0.0, 1.0);
    let mut col = (0x0a as f32, 0x0a as f32, 0x0b as f32);
    for w in stops.windows(2) {
        let ((d0, c0), (d1, c1)) = (w[0], w[1]);
        if d >= d0 && d <= d1 {
            let k = (d - d0) / (d1 - d0);
            col = (c0.0 as f32 + (c1.0 as f32 - c0.0 as f32) * k, c0.1 as f32 + (c1.1 as f32 - c0.1 as f32) * k, c0.2 as f32 + (c1.2 as f32 - c0.2 as f32) * k);
            break;
        }
    }
    // a faint mint breath in the lower left
    let m = (1.0 - ((u.0 * aspect * 0.5).powi(2) + ((1.0 - u.1) / 0.8).powi(2)).sqrt()).clamp(0.0, 1.0);
    let m = m * m * 0.10;
    Color32::from_rgb(
        (col.0 + (MINT.r() as f32 - col.0) * m) as u8,
        (col.1 + (MINT.g() as f32 - col.1) * m) as u8,
        (col.2 + (MINT.b() as f32 - col.2) * m) as u8,
    )
}

// ------------------------------------------------------------------------------------------------ containers

pub fn card<R>(ui: &mut Ui, add: impl FnOnce(&mut Ui) -> R) -> R {
    let (t0, delay) = anim::scene_next(ui.ctx());
    anim::reveal(ui, t0, delay, 14.0, |ui| {
        egui::Frame::new()
            .fill(PANEL)
            .stroke(Stroke::new(1.0, LINE))
            .corner_radius(cr(R_CARD))
            .inner_margin(Margin::same(26))
            .show(ui, |ui| {
                ui.set_width(ui.available_width());
                add(ui)
            })
            .inner
    })
}

/// The highlighted card of the site: a lavender glow in a corner of a dark card, and a hairline that catches the light now and then.
pub fn hero_card<R>(ui: &mut Ui, add: impl FnOnce(&mut Ui) -> R) -> R {
    let (t0, delay) = anim::scene_next(ui.ctx());
    anim::reveal(ui, t0, delay, 14.0, |ui| {
        let bg = ui.painter().add(Shape::Noop);
        let r = egui::Frame::new().stroke(Stroke::new(1.0, alpha(INK, 20))).corner_radius(cr(R_CARD + 4.0)).inner_margin(Margin::same(32)).show(ui, |ui| {
            ui.set_width(ui.available_width());
            add(ui)
        });
        let rr = r.response.rect;
        ui.painter().set(bg, rounded_gradient(rr, R_CARD + 4.0, |p| glow_color(rr, p)));
        // a glint that crosses the top edge now and then (the screen is only redrawn while it moves)
        let now = anim::time(ui.ctx());
        let (period, glint) = (9.0, 1.4);
        let ph = (now % period) as f32;
        if anim::reduced() {
            // no motion
        } else if ph < glint {
            let k = ph / glint;
            let edge = Rect::from_min_max(rr.left_top() + vec2(R_CARD, 0.0), pos2(rr.right() - R_CARD, rr.top() + 1.5));
            let x = edge.left() + (edge.width() + 200.0) * anim::ease_in_out(k) - 100.0;
            let cp = ui.painter().with_clip_rect(edge);
            let mut mesh = Mesh::default();
            let (c0, c1) = (alpha(MINT, 0), alpha(LAV, 230));
            for (i, (dx, c)) in [(0.0, c0), (100.0, c1), (200.0, alpha(ROSE, 0))].into_iter().enumerate() {
                mesh.colored_vertex(pos2(x + dx, edge.top()), c);
                mesh.colored_vertex(pos2(x + dx, edge.bottom()), c);
                if i > 0 {
                    let q = (i as u32 - 1) * 2;
                    mesh.add_triangle(q, q + 1, q + 2);
                    mesh.add_triangle(q + 1, q + 3, q + 2);
                }
            }
            cp.add(Shape::mesh(mesh));
            ui.ctx().request_repaint();
        } else {
            ui.ctx().request_repaint_after(std::time::Duration::from_secs_f64(period as f64 - ph as f64 + 0.02));
        }
        r.inner
    })
}

#[derive(Clone, Copy, PartialEq)]
pub enum Tone {
    Info,
    Ok,
    Warn,
    Bad,
}

/// A message bar: a rounded tinted box with a coloured dot. It slides in when it first appears.
pub fn notice(ui: &mut Ui, tone: Tone, text: &str) {
    let c = match tone {
        Tone::Info => MINT,
        Tone::Ok => OK,
        Tone::Warn => WARN,
        Tone::Bad => BAD,
    };
    let t0 = anim::first_seen(ui.ctx(), egui::Id::new(("notice", text)));
    anim::reveal(ui, t0, 0.0, 8.0, |ui| {
        let r = egui::Frame::new()
            .fill(alpha(c, 16))
            .stroke(Stroke::new(1.0, alpha(c, 60)))
            .corner_radius(cr(16.0))
            .inner_margin(Margin { left: 42, right: 18, top: 14, bottom: 14 })
            .show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.add(egui::Label::new(RichText::new(text).font(sans(14.0)).color(INK)).wrap());
            });
        let rr = r.response.rect;
        let dot = pos2(rr.left() + 21.0, rr.top() + 14.0 + 9.0);
        ui.painter().circle_filled(dot, 7.0, alpha(c, 40));
        ui.painter().circle_filled(dot, 3.5, c);
    });
}

// ------------------------------------------------------------------------------------------------ buttons

#[derive(Clone, Copy, PartialEq)]
pub enum Kind {
    Primary,
    Ghost,
}

/// A small chevron pointing right (the "more ›" of the site).
pub fn draw_chevron(painter: &egui::Painter, center: Pos2, color: Color32) {
    let s = Stroke::new(1.7, color);
    painter.line_segment([center + vec2(-2.5, -4.5), center + vec2(2.0, 0.0)], s);
    painter.line_segment([center + vec2(-2.5, 4.5), center + vec2(2.0, 0.0)], s);
}

pub fn draw_arrow(painter: &egui::Painter, center: Pos2, color: Color32) {
    let s = Stroke::new(1.5, color);
    painter.line_segment([center + vec2(-6.0, 0.0), center + vec2(6.0, 0.0)], s);
    painter.line_segment([center + vec2(2.0, -4.0), center + vec2(6.0, 0.0)], s);
    painter.line_segment([center + vec2(2.0, 4.0), center + vec2(6.0, 0.0)], s);
}

fn text_width(ui: &Ui, text: &str, font: &FontId) -> f32 {
    ui.painter().layout_no_wrap(text.to_string(), font.clone(), Color32::WHITE).size().x
}

pub fn button_ex(ui: &mut Ui, text: &str, kind: Kind, enabled: bool, arrow: bool, min_width: f32) -> Response {
    let font = sans_medium(15.5);
    let tw = text_width(ui, text, &font);
    let content_w = tw + if arrow { 22.0 } else { 0.0 };
    let w = (content_w + 56.0).max(min_width);
    let (rect, resp) = ui.allocate_exact_size(vec2(w, 46.0), if enabled { Sense::click() } else { Sense::hover() });
    let ctx = ui.ctx().clone();
    let h = if enabled { anim::fade(&ctx, resp.id.with("hover"), resp.hovered(), 0.2) } else { 0.0 };
    let press = if enabled { anim::fade(&ctx, resp.id.with("press"), resp.is_pointer_button_down_on(), 0.08) } else { 0.0 };
    let (fill, stroke, fg) = match (kind, enabled) {
        (_, false) => (Color32::TRANSPARENT, Stroke::new(1.0, LINE), DIM),
        (Kind::Primary, true) => {
            let f = anim::mix(INK, Color32::WHITE, h);
            (anim::mix(f, INK, press * 0.5), Stroke::NONE, ACCENT_INK)
        }
        (Kind::Ghost, true) => (alpha(INK, (12.0 * h + 14.0 * press) as u8), Stroke::new(1.0, anim::mix(alpha(INK, 90), INK, h)), INK),
    };
    let p = ui.painter();
    // the site scales a button up a little under the pointer
    let r = rect.expand(2.0 * h - press * 1.5);
    let rad = r.height() / 2.0;
    if kind == Kind::Primary && enabled && h > 0.01 {
        for k in 1..=4 {
            p.rect_filled(r.expand(k as f32 * 3.0 * h), cr(rad + k as f32 * 3.0 * h), alpha(Color32::WHITE, (14.0 * h / k as f32) as u8));
        }
    }
    p.rect(r, cr(rad), fill, stroke, StrokeKind::Inside);
    let x0 = r.center().x - content_w / 2.0;
    let g = p.layout_no_wrap(text.to_string(), font, fg);
    p.galley(pos2(x0, r.center().y - g.size().y / 2.0), g, fg);
    if arrow {
        draw_chevron(p, pos2(x0 + tw + 14.0 + 3.0 * anim::ease_out(h), r.center().y), fg);
    }
    if enabled && resp.hovered() {
        ctx.set_cursor_icon(egui::CursorIcon::PointingHand);
    }
    resp
}

pub fn primary(ui: &mut Ui, text: &str, enabled: bool) -> Response {
    button_ex(ui, text, Kind::Primary, enabled, true, 0.0)
}

pub fn ghost(ui: &mut Ui, text: &str) -> Response {
    button_ex(ui, text, Kind::Ghost, true, false, 0.0)
}

/// A text link like the "Learn more ›" of the site: mint, a chevron that steps forward on hover.
pub fn link(ui: &mut Ui, text: &str) -> Response {
    let font = sans_medium(14.5);
    let w = text_width(ui, text, &font) + 16.0;
    let (rect, resp) = ui.allocate_exact_size(vec2(w, 24.0), Sense::click());
    let h = anim::fade(ui.ctx(), resp.id.with("hover"), resp.hovered(), 0.16);
    let c = anim::mix(MINT, MINT_HOVER, h);
    let g = ui.painter().layout_no_wrap(text.to_string(), font, c);
    let tw = g.size().x;
    ui.painter().galley(pos2(rect.left(), rect.center().y - g.size().y / 2.0), g, c);
    draw_chevron(ui.painter(), pos2(rect.left() + tw + 8.0 + 3.0 * h, rect.center().y + 0.5), c);
    if resp.hovered() {
        ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
    }
    resp
}

/// A small pill labelled "Copy" that turns into "Copied" for two seconds.
pub fn copy_button(ui: &mut Ui, id: &str, text: &str) -> Response {
    let key = egui::Id::new(("copied", id));
    let now = ui.input(|i| i.time);
    let at: Option<f64> = ui.data(|d| d.get_temp(key));
    let just = at.is_some_and(|t| now - t < 2.0);
    let label = if just { "Copied" } else { "Copy" };
    let font = sans_medium(13.0);
    let tw = text_width(ui, label, &font);
    let (rect, resp) = ui.allocate_exact_size(vec2((tw + 40.0).max(88.0), 32.0), Sense::click());
    let h = anim::fade(ui.ctx(), resp.id.with("hover"), resp.hovered(), 0.16);
    let ok = anim::fade(ui.ctx(), resp.id.with("ok"), just, 0.2);
    let c = anim::mix(anim::mix(INK2, INK, h), OK, ok);
    ui.painter().rect(rect, cr(16.0), alpha(OK, (22.0 * ok) as u8), Stroke::new(1.0, anim::mix(anim::mix(LINE2, alpha(INK, 110), h), alpha(OK, 160), ok)), StrokeKind::Inside);
    let off = if just { 9.0 } else { 0.0 };
    let g = ui.painter().layout_no_wrap(label.to_string(), font, c);
    ui.painter().galley(pos2(rect.center().x - tw / 2.0 + off, rect.center().y - g.size().y / 2.0), g, c);
    if just {
        crate::fx::check(ui.painter(), pos2(rect.center().x - tw / 2.0 - 2.0, rect.center().y), 9.0, ok, OK, 1.6);
    }
    if resp.clicked() {
        ui.ctx().copy_text(text.to_string());
        ui.data_mut(|d| d.insert_temp(key, now));
    }
    if just {
        ui.ctx().request_repaint_after(std::time::Duration::from_millis(250));
    }
    if resp.hovered() {
        ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
    }
    resp
}

// ------------------------------------------------------------------------------------------------ fields

/// Draws the glow of a focused field over its box.
fn focus_glow(ui: &Ui, resp: &Response) {
    let f = anim::fade(ui.ctx(), resp.id.with("focus"), resp.has_focus(), 0.22);
    if f > 0.01 {
        for k in 1..=3 {
            ui.painter().rect_stroke(resp.rect.expand(k as f32 * 1.6), cr(R_FIELD + k as f32 * 1.6), Stroke::new(1.5, alpha(MINT, (34.0 * f / k as f32) as u8)), StrokeKind::Outside);
        }
    }
}

/// A labelled text field: the label in mono capitals, then a round dark box that glows mint when focused.
pub fn field(ui: &mut Ui, title: &str, text: &mut String, hint: &str, password: bool, monospace: bool) -> Response {
    label(ui, title);
    ui.add_space(-4.0);
    let r = ui.add(
        egui::TextEdit::singleline(text)
            .password(password)
            .hint_text(RichText::new(hint).color(DIM))
            .font(if monospace { mono(14.0) } else { sans(15.5) })
            .text_color(INK)
            .margin(Margin::symmetric(16, 13))
            .desired_width(f32::INFINITY),
    );
    focus_glow(ui, &r);
    r
}

pub fn field_multiline(ui: &mut Ui, title: &str, text: &mut String, hint: &str, rows: usize, monospace: bool) -> Response {
    label(ui, title);
    ui.add_space(-4.0);
    let r = ui.add(
        egui::TextEdit::multiline(text)
            .hint_text(RichText::new(hint).color(DIM))
            .font(if monospace { mono(14.0) } else { sans(15.5) })
            .text_color(INK)
            .margin(Margin::symmetric(16, 13))
            .desired_rows(rows)
            .desired_width(f32::INFINITY),
    );
    focus_glow(ui, &r);
    r
}

/// A check box with soft corners; the tick draws itself.
pub fn checkbox(ui: &mut Ui, checked: &mut bool, text: &str) -> Response {
    let galley = ui.painter().layout(text.to_string(), sans(14.5), INK2, (ui.available_width() - 40.0).max(120.0));
    let h = galley.size().y.max(22.0);
    let (rect, mut resp) = ui.allocate_exact_size(vec2(ui.available_width(), h), Sense::click());
    if resp.clicked() {
        *checked = !*checked;
        resp.mark_changed();
    }
    let b = Rect::from_min_size(rect.left_top() + vec2(0.0, (h - 22.0) / 2.0), vec2(22.0, 22.0));
    let hv = anim::fade(ui.ctx(), resp.id.with("hover"), resp.hovered(), 0.15);
    let on = anim::fade(ui.ctx(), resp.id.with("on"), *checked, 0.22);
    ui.painter().rect(b, cr(7.0), anim::mix(BG2, INK, on), Stroke::new(1.0, anim::mix(anim::mix(LINE2, INK2, hv), INK, on)), StrokeKind::Inside);
    if on > 0.0 {
        crate::fx::check(ui.painter(), b.center(), 11.0, on, ACCENT_INK, 2.0);
    }
    ui.painter().galley(rect.left_top() + vec2(34.0, 0.0), galley, INK2);
    if resp.hovered() {
        ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
    }
    resp
}

/// A password-strength meter: four round bars that fill and change colour.
pub fn strength_meter(ui: &mut Ui, level: u8, text: &str) {
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 5.0;
        let colors = [BAD, WARN, MINT, OK];
        for i in 0..4u8 {
            let (r, _) = ui.allocate_exact_size(vec2(44.0, 5.0), Sense::hover());
            let on = !text.is_empty() && (i <= level);
            let k = anim::fade(ui.ctx(), egui::Id::new(("meter", r.min.x as i32, r.min.y as i32)), on, 0.25);
            ui.painter().rect_filled(r, cr(3.0), LINE2);
            let w = r.width() * k;
            if w > 0.5 {
                ui.painter().rect_filled(Rect::from_min_size(r.min, vec2(w, r.height())), cr(3.0), colors[level as usize]);
            }
        }
        ui.add_space(8.0);
        if !text.is_empty() {
            ui.label(RichText::new(text).font(sans(13.0)).color(MUTE));
        }
    });
}

/// A tag like "Testnet": a pill with a thin outline.
pub fn chip(ui: &mut Ui, text: &str, color: Color32) -> Response {
    let font = mono_medium(10.5);
    let w = text_width(ui, text, &font) + 22.0;
    let (rect, resp) = ui.allocate_exact_size(vec2(w, 24.0), Sense::hover());
    ui.painter().rect(rect, cr(12.0), alpha(color, 14), Stroke::new(1.0, alpha(color, 80)), StrokeKind::Inside);
    let g = ui.painter().layout_no_wrap(text.to_string(), font, color);
    ui.painter().galley(pos2(rect.left() + 11.0, rect.center().y - g.size().y / 2.0), g, color);
    resp
}

pub fn dot(ui: &mut Ui, color: Color32) {
    let (rect, _) = ui.allocate_exact_size(vec2(10.0, 18.0), Sense::hover());
    ui.painter().circle_filled(rect.center(), 3.5, color);
    ui.painter().circle_filled(rect.center(), 6.0, alpha(color, 36));
}

/// A row of exclusive choices: pills, the chosen one lifted like the section tabs of the site. Returns true when the value changed.
pub fn segmented(ui: &mut Ui, id: &str, options: &[(&str, u32)], value: &mut u32) -> bool {
    let mut changed = false;
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 6.0;
        for (label, v) in options {
            let font = sans_medium(13.5);
            let w = text_width(ui, label, &font) + 34.0;
            let (rect, resp) = ui.allocate_exact_size(vec2(w, 36.0), Sense::click());
            let on = *value == *v;
            let h = anim::fade(ui.ctx(), resp.id.with(("seg", id)), resp.hovered(), 0.15);
            let a = anim::fade(ui.ctx(), resp.id.with(("segon", id)), on, 0.25);
            ui.painter().rect(rect, cr(18.0), anim::mix(alpha(INK, (8.0 * h) as u8), PANEL2, a), Stroke::new(1.0, anim::mix(LINE2, alpha(INK, 40), a)), StrokeKind::Inside);
            let col = anim::mix(anim::mix(MUTE, INK, h), INK, a);
            let g = ui.painter().layout_no_wrap(label.to_string(), font, col);
            ui.painter().galley(pos2(rect.center().x - g.size().x / 2.0, rect.center().y - g.size().y / 2.0), g, col);
            if resp.hovered() {
                ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
            }
            if resp.clicked() && !on {
                *value = *v;
                changed = true;
            }
        }
    });
    changed
}
