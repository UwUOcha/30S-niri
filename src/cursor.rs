use std::cell::RefCell;
use std::collections::HashMap;
use std::env;
use std::ffi::{c_char, c_void, CString};
use std::fs::{self, File};
use std::io::Read;
use std::os::unix::ffi::OsStrExt;
use std::path::Path;
use std::rc::Rc;
use std::sync::OnceLock;

use anyhow::{anyhow, Context};
use pangocairo::cairo::{self, ImageSurface};
use serde::Deserialize;
use smithay::backend::allocator::Fourcc;
use smithay::backend::renderer::element::memory::MemoryRenderBuffer;
use smithay::input::pointer::{CursorIcon, CursorImageStatus, CursorImageSurfaceData};
use smithay::reexports::wayland_server::protocol::wl_surface::WlSurface;
use smithay::utils::{IsAlive, Logical, Physical, Point, Transform};
use smithay::wayland::compositor::with_states;
use xcursor::parser::{parse_xcursor, Image};
use xcursor::CursorTheme;

/// Some default looking `left_ptr` icon.
static FALLBACK_CURSOR_DATA: &[u8] = include_bytes!("../resources/cursor.rgba");

type XCursorCache = HashMap<(CursorIcon, i32), Option<Rc<XCursor>>>;

#[repr(C)]
struct RsvgRectangle {
    x: f64,
    y: f64,
    width: f64,
    height: f64,
}

struct RsvgLib {
    new_from_file: unsafe extern "C" fn(*const c_char, *mut *mut c_void) -> *mut c_void,
    render_document:
        unsafe extern "C" fn(*mut c_void, *mut c_void, *const RsvgRectangle, *mut *mut c_void) -> i32,
    g_object_unref: unsafe extern "C" fn(*mut c_void),
    g_error_free: unsafe extern "C" fn(*mut c_void),
}

// Function pointers loaded from a permanent dlopen handle are safe to share across threads.
unsafe impl Send for RsvgLib {}
unsafe impl Sync for RsvgLib {}

impl RsvgLib {
    fn get() -> Option<&'static Self> {
        static LIB: OnceLock<Option<RsvgLib>> = OnceLock::new();
        LIB.get_or_init(|| unsafe {
            let handle = libc::dlopen(
                c"librsvg-2.so.2".as_ptr(),
                libc::RTLD_LAZY | libc::RTLD_LOCAL,
            );
            if handle.is_null() {
                return None;
            }
            let sym = |name: &std::ffi::CStr| {
                let p = libc::dlsym(handle, name.as_ptr());
                if !p.is_null() {
                    p
                } else {
                    libc::dlsym(libc::RTLD_DEFAULT, name.as_ptr())
                }
            };
            let new_from_file = sym(c"rsvg_handle_new_from_file");
            let render_document = sym(c"rsvg_handle_render_document");
            let g_object_unref = sym(c"g_object_unref");
            let g_error_free = sym(c"g_error_free");
            if new_from_file.is_null()
                || render_document.is_null()
                || g_object_unref.is_null()
                || g_error_free.is_null()
            {
                return None;
            }
            Some(Self {
                new_from_file: std::mem::transmute(new_from_file),
                render_document: std::mem::transmute(render_document),
                g_object_unref: std::mem::transmute(g_object_unref),
                g_error_free: std::mem::transmute(g_error_free),
            })
        })
        .as_ref()
    }

    fn render_svg(&self, svg_path: &Path, target_px: i32) -> Option<Vec<u8>> {
        let path_cstr = CString::new(svg_path.as_os_str().as_bytes()).ok()?;
        let surface = ImageSurface::create(cairo::Format::ARgb32, target_px, target_px).ok()?;
        let cr = cairo::Context::new(&surface).ok()?;

        let mut err: *mut c_void = std::ptr::null_mut();
        let handle = unsafe { (self.new_from_file)(path_cstr.as_ptr(), &mut err) };
        if !err.is_null() {
            unsafe { (self.g_error_free)(err) };
            err = std::ptr::null_mut();
        }
        if handle.is_null() {
            return None;
        }

        let viewport = RsvgRectangle {
            x: 0.0,
            y: 0.0,
            width: f64::from(target_px),
            height: f64::from(target_px),
        };
        let ok = unsafe {
            (self.render_document)(handle, cr.to_raw_none().cast::<c_void>(), &viewport, &mut err)
        };
        if !err.is_null() {
            unsafe { (self.g_error_free)(err) };
        }
        unsafe { (self.g_object_unref)(handle) };
        drop(cr);

        if ok == 0 {
            return None;
        }

        let stride = surface.stride() as usize;
        let row_bytes = (target_px as usize) * 4;
        let data = surface.take_data().ok()?;
        if stride == row_bytes {
            Some(data.to_vec())
        } else {
            let mut out = Vec::with_capacity(row_bytes * target_px as usize);
            for y in 0..target_px as usize {
                let start = y * stride;
                out.extend_from_slice(&data[start..start + row_bytes]);
            }
            Some(out)
        }
    }
}

#[derive(Deserialize)]
struct ScalableCursorEntry {
    filename: String,
    hotspot_x: f64,
    hotspot_y: f64,
    nominal_size: f64,
    #[serde(default)]
    delay: u32,
}

fn load_scalable_svg_cursor(icon_path: &Path, name: &str, target_px: i32) -> Option<XCursor> {
    let rsvg = RsvgLib::get()?;
    let theme_dir = icon_path.parent()?.parent()?;
    let scalable_root = theme_dir.join("cursors_scalable");
    if !scalable_root.is_dir() {
        return None;
    }

    let mut dir = scalable_root.join(name);
    if !dir.join("metadata.json").is_file() {
        let target = fs::read_link(icon_path).ok()?;
        let target_name = target.file_name()?;
        dir = scalable_root.join(target_name);
        if !dir.join("metadata.json").is_file() {
            return None;
        }
    }

    let meta_bytes = fs::read(dir.join("metadata.json")).ok()?;
    let entries: Vec<ScalableCursorEntry> = serde_json::from_slice(&meta_bytes).ok()?;
    if entries.is_empty() {
        return None;
    }

    let px = target_px.clamp(16, 384);
    let mut images = Vec::with_capacity(entries.len());
    for entry in &entries {
        let svg_path = dir.join(&entry.filename);
        let pixels_rgba = rsvg.render_svg(&svg_path, px)?;
        let ratio = f64::from(px) / entry.nominal_size.max(1.0);
        let max_coord = f64::from(px - 1);
        let xhot = (entry.hotspot_x * ratio).round().clamp(0.0, max_coord) as u32;
        let yhot = (entry.hotspot_y * ratio).round().clamp(0.0, max_coord) as u32;
        images.push(Image {
            size: px as u32,
            width: px as u32,
            height: px as u32,
            xhot,
            yhot,
            delay: entry.delay,
            pixels_rgba,
            pixels_argb: vec![],
        });
    }

    let animation_duration = images.iter().fold(0, |acc, image| acc + image.delay);
    Some(XCursor {
        images,
        animation_duration,
    })
}

pub struct CursorManager {
    theme: CursorTheme,
    size: u8,
    current_cursor: CursorImageStatus,
    named_cursor_cache: RefCell<XCursorCache>,
    sized_cursor_cache: RefCell<XCursorCache>,
}

impl CursorManager {
    pub fn new(theme: &str, size: u8) -> Self {
        Self::ensure_env(theme, size);

        let theme = CursorTheme::load(theme);

        Self {
            theme,
            size,
            current_cursor: CursorImageStatus::default_named(),
            named_cursor_cache: Default::default(),
            sized_cursor_cache: Default::default(),
        }
    }

    pub fn size(&self) -> u8 {
        self.size
    }

    /// Reload the cursor theme.
    pub fn reload(&mut self, theme: &str, size: u8) {
        Self::ensure_env(theme, size);
        self.theme = CursorTheme::load(theme);
        self.size = size;
        self.named_cursor_cache.get_mut().clear();
        self.sized_cursor_cache.get_mut().clear();
    }

    /// Checks if the cursor WlSurface is alive, and if not, cleans it up.
    pub fn check_cursor_image_surface_alive(&mut self) {
        if let CursorImageStatus::Surface(surface) = &self.current_cursor {
            if !surface.alive() {
                self.current_cursor = CursorImageStatus::default_named();
            }
        }
    }

    /// Get the current rendering cursor.
    pub fn get_render_cursor(&self, scale: i32) -> RenderCursor {
        match self.current_cursor.clone() {
            CursorImageStatus::Hidden => RenderCursor::Hidden,
            CursorImageStatus::Surface(surface) => {
                let hotspot = with_states(&surface, |states| {
                    states
                        .data_map
                        .get::<CursorImageSurfaceData>()
                        .unwrap()
                        .lock()
                        .unwrap()
                        .hotspot
                });

                RenderCursor::Surface { hotspot, surface }
            }
            CursorImageStatus::Named(icon) => self.get_render_cursor_named(icon, scale),
        }
    }

    fn get_render_cursor_named(&self, icon: CursorIcon, scale: i32) -> RenderCursor {
        self.get_cursor_with_name(icon, scale)
            .map(|cursor| RenderCursor::Named {
                icon,
                scale,
                cursor,
            })
            .unwrap_or_else(|| RenderCursor::Named {
                icon: Default::default(),
                scale,
                cursor: self.get_default_cursor(scale),
            })
    }

    pub fn is_current_cursor_animated(&self, scale: i32) -> bool {
        match &self.current_cursor {
            CursorImageStatus::Hidden => false,
            CursorImageStatus::Surface(_) => false,
            CursorImageStatus::Named(icon) => self
                .get_cursor_with_name(*icon, scale)
                .unwrap_or_else(|| self.get_default_cursor(scale))
                .is_animated_cursor(),
        }
    }

    /// Get named cursor for the given `icon` and `scale`.
    pub fn get_cursor_with_name(&self, icon: CursorIcon, scale: i32) -> Option<Rc<XCursor>> {
        self.named_cursor_cache
            .borrow_mut()
            .entry((icon, scale))
            .or_insert_with_key(|(icon, scale)| {
                let size = self.size as i32 * scale;
                let mut cursor = Self::load_xcursor(&self.theme, icon.name(), size);

                // Check alternative names to account for non-compliant themes.
                if cursor.is_err() {
                    for name in icon.alt_names() {
                        cursor = Self::load_xcursor(&self.theme, name, size);
                        if cursor.is_ok() {
                            break;
                        }
                    }
                }

                if let Err(err) = &cursor {
                    warn!("error loading xcursor {}@{size}: {err:?}", icon.name());
                }

                // The default cursor must always have a fallback.
                if *icon == CursorIcon::Default && cursor.is_err() {
                    cursor = Ok(Self::fallback_cursor());
                }

                cursor.ok().map(Rc::new)
            })
            .clone()
    }

    /// Get default cursor.
    pub fn get_default_cursor(&self, scale: i32) -> Rc<XCursor> {
        // The default cursor always has a fallback.
        self.get_cursor_with_name(CursorIcon::Default, scale)
            .unwrap()
    }

    /// Get a crisp high-resolution cursor for `target_px` (renders KDE `cursors_scalable/*.svg`
    /// vectors directly when available, otherwise picks the smallest native XCursor size >=
    /// `target_px`, falling back to the highest available size in the cursor file).
    pub fn get_cursor_for_px(&self, icon: CursorIcon, target_px: i32) -> Option<Rc<XCursor>> {
        let target_px = target_px.clamp(16, 384);
        let mut cache = self.sized_cursor_cache.borrow_mut();
        if cache.len() > 256 {
            cache.clear();
        }
        cache
            .entry((icon, target_px))
            .or_insert_with_key(|(icon, target_px)| {
                let mut cursor = Self::load_xcursor_at_least(&self.theme, icon.name(), *target_px);
                if cursor.is_err() {
                    for name in icon.alt_names() {
                        cursor = Self::load_xcursor_at_least(&self.theme, name, *target_px);
                        if cursor.is_ok() {
                            break;
                        }
                    }
                }
                if *icon == CursorIcon::Default && cursor.is_err() {
                    cursor = Ok(Self::fallback_cursor());
                }
                cursor.ok().map(Rc::new)
            })
            .clone()
    }

    /// Currently used cursor_image as a cursor provider.
    pub fn cursor_image(&self) -> &CursorImageStatus {
        &self.current_cursor
    }

    /// Set new cursor image provider.
    pub fn set_cursor_image(&mut self, cursor: CursorImageStatus) {
        self.current_cursor = cursor;
    }

    /// Load the cursor with the given `name` from the file system picking the closest
    /// one to the given `size`.
    fn load_xcursor(theme: &CursorTheme, name: &str, size: i32) -> anyhow::Result<XCursor> {
        let _span = tracy_client::span!("load_xcursor");

        let path = theme
            .load_icon(name)
            .ok_or_else(|| anyhow!("no default icon"))?;

        let mut file = File::open(path).context("error opening cursor icon file")?;
        let mut buf = vec![];
        file.read_to_end(&mut buf)
            .context("error reading cursor icon file")?;

        let mut images = parse_xcursor(&buf).context("error parsing cursor icon file")?;

        let (width, height) = images
            .iter()
            .min_by_key(|image| (size - image.size as i32).abs())
            .map(|image| (image.width, image.height))
            .unwrap();

        images.retain(move |image| image.width == width && image.height == height);

        let animation_duration = images.iter().fold(0, |acc, image| acc + image.delay);

        Ok(XCursor {
            images,
            animation_duration,
        })
    }

    /// Load the cursor at >= `target_px` (vector SVG if the theme provides `cursors_scalable/`,
    /// else native hi-res XCursor frame).
    fn load_xcursor_at_least(
        theme: &CursorTheme,
        name: &str,
        target_px: i32,
    ) -> anyhow::Result<XCursor> {
        let _span = tracy_client::span!("load_xcursor_at_least");

        let path = theme
            .load_icon(name)
            .ok_or_else(|| anyhow!("no default icon"))?;

        if let Some(svg_cursor) = load_scalable_svg_cursor(&path, name, target_px) {
            return Ok(svg_cursor);
        }

        let mut file = File::open(&path).context("error opening cursor icon file")?;
        let mut buf = vec![];
        file.read_to_end(&mut buf)
            .context("error reading cursor icon file")?;

        let mut images = parse_xcursor(&buf).context("error parsing cursor icon file")?;

        let (width, height) = images
            .iter()
            .filter(|image| image.size as i32 >= target_px)
            .min_by_key(|image| image.size)
            .or_else(|| images.iter().max_by_key(|image| image.size))
            .map(|image| (image.width, image.height))
            .ok_or_else(|| anyhow!("empty xcursor file"))?;

        images.retain(move |image| image.width == width && image.height == height);

        let animation_duration = images.iter().fold(0, |acc, image| acc + image.delay);

        Ok(XCursor {
            images,
            animation_duration,
        })
    }

    /// Set the common XCURSOR env variables.
    fn ensure_env(theme: &str, size: u8) {
        env::set_var("XCURSOR_THEME", theme);
        env::set_var("XCURSOR_SIZE", size.to_string());
    }

    fn fallback_cursor() -> XCursor {
        let images = vec![Image {
            size: 32,
            width: 64,
            height: 64,
            xhot: 1,
            yhot: 1,
            delay: 0,
            pixels_rgba: Vec::from(FALLBACK_CURSOR_DATA),
            pixels_argb: vec![],
        }];

        XCursor {
            images,
            animation_duration: 0,
        }
    }
}

/// The cursor prepared for renderer.
pub enum RenderCursor {
    Hidden,
    Surface {
        hotspot: Point<i32, Logical>,
        surface: WlSurface,
    },
    Named {
        icon: CursorIcon,
        scale: i32,
        cursor: Rc<XCursor>,
    },
}

type TextureCache = HashMap<(CursorIcon, i32), Vec<MemoryRenderBuffer>>;
type ZoomedCache =
    HashMap<(usize, CursorIcon, i32, usize, u32, u32, bool), (MemoryRenderBuffer, f64, f64)>;

#[inline]
fn mitchell_weight(x: f64) -> f64 {
    let x = x.abs();
    if x < 1. {
        ((7. * x - 12.) * x * x + (16. / 3.)) / 6.
    } else if x < 2. {
        ((((-7. / 3.) * x + 12.) * x - 20.) * x + (32. / 3.)) / 6.
    } else {
        0.
    }
}

/// Separable Mitchell-Netravali (B=1/3, C=1/3) resampler with adaptive downscale support,
/// transparent zero-padding outside image bounds, and premultiplied-alpha preservation.
fn resample_mitchell(src: &[u8], w: usize, h: usize, nw: usize, nh: usize) -> Vec<u8> {
    if w == nw && h == nh {
        return src.to_vec();
    }

    // Horizontal pass: w x h -> nw x h
    let scale_x = (w as f64 / nw as f64).max(1.);
    let support_x = 2. * scale_x;
    let mut tmp = vec![[0.0f64; 4]; nw * h];
    for x in 0..nw {
        let center = (x as f64 + 0.5) * w as f64 / nw as f64 - 0.5;
        let left = (center - support_x).floor() as isize;
        let right = (center + support_x).ceil() as isize;
        let mut wsum = 0.0f64;
        for sx in left..=right {
            wsum += mitchell_weight((sx as f64 - center) / scale_x);
        }
        let inv_w = if wsum.abs() > 1e-9 { 1. / wsum } else { 0. };
        let sx0 = left.max(0) as usize;
        let sx1 = right.min(w as isize - 1);
        if sx1 < sx0 as isize {
            continue;
        }
        for sx in sx0..=(sx1 as usize) {
            let wt = mitchell_weight((sx as f64 - center) / scale_x) * inv_w;
            if wt == 0. {
                continue;
            }
            for y in 0..h {
                let s = (y * w + sx) * 4;
                let dst = &mut tmp[y * nw + x];
                for c in 0..4 {
                    dst[c] += f64::from(src[s + c]) * wt;
                }
            }
        }
    }

    // Vertical pass: nw x h -> nw x nh
    let scale_y = (h as f64 / nh as f64).max(1.);
    let support_y = 2. * scale_y;
    let mut px = vec![0u8; nw * nh * 4];
    for y in 0..nh {
        let center = (y as f64 + 0.5) * h as f64 / nh as f64 - 0.5;
        let top = (center - support_y).floor() as isize;
        let bottom = (center + support_y).ceil() as isize;
        let mut wsum = 0.0f64;
        for sy in top..=bottom {
            wsum += mitchell_weight((sy as f64 - center) / scale_y);
        }
        let inv_w = if wsum.abs() > 1e-9 { 1. / wsum } else { 0. };
        let sy0 = top.max(0) as usize;
        let sy1 = bottom.min(h as isize - 1);
        for x in 0..nw {
            let mut acc = [0.0f64; 4];
            if sy1 >= sy0 as isize {
                for sy in sy0..=(sy1 as usize) {
                    let wt = mitchell_weight((sy as f64 - center) / scale_y) * inv_w;
                    let row = tmp[sy * nw + x];
                    for c in 0..4 {
                        acc[c] += row[c] * wt;
                    }
                }
            }
            let a = acc[3].clamp(0., 255.);
            let d = (y * nw + x) * 4;
            px[d] = acc[0].clamp(0., a).round() as u8;
            px[d + 1] = acc[1].clamp(0., a).round() as u8;
            px[d + 2] = acc[2].clamp(0., a).round() as u8;
            px[d + 3] = a.round() as u8;
        }
    }

    px
}

#[derive(Default)]
pub struct CursorTextureCache {
    cache: RefCell<TextureCache>,
    zoomed: RefCell<ZoomedCache>,
}

impl CursorTextureCache {
    pub fn clear(&mut self) {
        self.cache.get_mut().clear();
        self.zoomed.get_mut().clear();
    }

    /// Return a zoomed buffer sized `(target_w, target_h)` along with the scaled hotspot
    /// `(hot_x, hot_y)` in physical pixels of the returned buffer.
    #[allow(clippy::too_many_arguments)]
    pub fn get_zoomed(
        &self,
        icon: CursorIcon,
        scale: i32,
        cursor: &XCursor,
        idx: usize,
        target_w: usize,
        target_h: usize,
        pixelated: bool,
    ) -> (MemoryRenderBuffer, f64, f64) {
        let nw = target_w.max(1);
        let nh = target_h.max(1);
        let key = (
            cursor as *const XCursor as usize,
            icon,
            scale,
            idx,
            nw as u32,
            nh as u32,
            pixelated,
        );
        let mut zoomed = self.zoomed.borrow_mut();
        if zoomed.len() > 512 {
            zoomed.clear();
        }
        zoomed
            .entry(key)
            .or_insert_with(|| {
                let frame = &cursor.frames()[idx];
                let (w, h) = (frame.width as usize, frame.height as usize);
                let px = if w == nw && h == nh {
                    frame.pixels_rgba.clone()
                } else if pixelated {
                    let mut out = vec![0u8; nw * nh * 4];
                    for y in 0..nh {
                        let sy = (((y as f64 + 0.5) * h as f64 / nh as f64) as usize).min(h - 1);
                        for x in 0..nw {
                            let sx =
                                (((x as f64 + 0.5) * w as f64 / nw as f64) as usize).min(w - 1);
                            let s = (sy * w + sx) * 4;
                            let d = (y * nw + x) * 4;
                            out[d..d + 4].copy_from_slice(&frame.pixels_rgba[s..s + 4]);
                        }
                    }
                    out
                } else {
                    resample_mitchell(&frame.pixels_rgba, w, h, nw, nh)
                };
                let buf = MemoryRenderBuffer::from_slice(
                    &px,
                    Fourcc::Argb8888,
                    (nw as i32, nh as i32),
                    scale,
                    Transform::Normal,
                    None,
                );
                let hot_x = f64::from(frame.xhot) * (nw as f64 / w.max(1) as f64);
                let hot_y = f64::from(frame.yhot) * (nh as f64 / h.max(1) as f64);
                (buf, hot_x, hot_y)
            })
            .clone()
    }

    pub fn drop_zoomed(&self) {
        let mut zoomed = self.zoomed.borrow_mut();
        if !zoomed.is_empty() {
            zoomed.clear();
        }
    }

    pub fn get(
        &self,
        icon: CursorIcon,
        scale: i32,
        cursor: &XCursor,
        idx: usize,
    ) -> MemoryRenderBuffer {
        self.cache
            .borrow_mut()
            .entry((icon, scale))
            .or_insert_with(|| {
                cursor
                    .frames()
                    .iter()
                    .map(|frame| {
                        MemoryRenderBuffer::from_slice(
                            &frame.pixels_rgba,
                            Fourcc::Argb8888,
                            (frame.width as i32, frame.height as i32),
                            scale,
                            Transform::Normal,
                            None,
                        )
                    })
                    .collect()
            })[idx]
            .clone()
    }
}

// The XCursorBuffer implementation is inspired by `wayland-rs`, thus provided under MIT license.

/// The state of the `NamedCursor`.
pub struct XCursor {
    /// The image for the underlying named cursor.
    images: Vec<Image>,
    /// The total duration of the animation.
    animation_duration: u32,
}

impl XCursor {
    /// Given a time, calculate which frame to show, and how much time remains until the next frame.
    ///
    /// Time will wrap, so if for instance the cursor has an animation lasting 100ms,
    /// then calling this function with 5ms and 105ms as input gives the same output.
    pub fn frame(&self, mut millis: u32) -> (usize, &Image) {
        if self.animation_duration == 0 {
            return (0, &self.images[0]);
        }

        millis %= self.animation_duration;

        let mut res = 0;
        for (i, img) in self.images.iter().enumerate() {
            if millis < img.delay {
                res = i;
                break;
            }
            millis -= img.delay;
        }

        (res, &self.images[res])
    }

    /// Get the frames for the given `XCursor`.
    pub fn frames(&self) -> &[Image] {
        &self.images
    }

    /// Check whether the cursor is animated.
    pub fn is_animated_cursor(&self) -> bool {
        self.images.len() > 1
    }

    /// Get hotspot for the given `image`.
    pub fn hotspot(image: &Image) -> Point<i32, Physical> {
        (image.xhot as i32, image.yhot as i32).into()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mitchell_no_top_edge_artifact_and_premul() {
        let (w, h) = (24, 24);
        let mut src = vec![0u8; w * h * 4];
        // Transparent top row y=0, opaque white arrow tip starting at y=1.
        for x in 4..8 {
            let i = (1 * w + x) * 4;
            src[i..i + 4].copy_from_slice(&[255, 255, 255, 255]);
        }
        let out = resample_mitchell(&src, w, h, 84, 84);
        // Very top row y=0 must stay nearly transparent (no bright horizontal bar).
        for x in 0..84 {
            let i = x * 4;
            assert!(
                out[i + 3] < 40,
                "unexpected bright top-edge pixel at x={x}: {:?}",
                &out[i..i + 4]
            );
        }
        // Premultiplied alpha invariant: B, G, R <= A everywhere.
        for chunk in out.chunks_exact(4) {
            assert!(chunk[0] <= chunk[3] && chunk[1] <= chunk[3] && chunk[2] <= chunk[3]);
        }
    }

    #[test]
    fn mitchell_downscale_from_96_preserves_premul() {
        let (w, h) = (96, 96);
        let mut src = vec![0u8; w * h * 4];
        for y in 8..88 {
            for x in 8..=(y.min(60)) {
                let i = (y * w + x) * 4;
                src[i..i + 4].copy_from_slice(&[240, 240, 240, 255]);
            }
        }
        for dst in [24, 52, 84] {
            let out = resample_mitchell(&src, w, h, dst, dst);
            assert_eq!(out.len(), dst * dst * 4);
            let mut opaque = 0usize;
            for chunk in out.chunks_exact(4) {
                assert!(chunk[0] <= chunk[3] && chunk[1] <= chunk[3] && chunk[2] <= chunk[3]);
                if chunk[3] > 200 {
                    opaque += 1;
                }
            }
            assert!(opaque > 0);
        }
    }

    #[test]
    fn scalable_svg_renders_if_breeze_installed() {
        let icon_path = Path::new("/usr/share/icons/breeze_cursors/cursors/left_ptr");
        if !icon_path.exists() {
            return;
        }
        let cur = load_scalable_svg_cursor(icon_path, "left_ptr", 128)
            .expect("breeze_cursors cursors_scalable should render via librsvg");
        let frame = &cur.frames()[0];
        assert_eq!((frame.width, frame.height), (128, 128));
        assert!(frame.pixels_rgba.chunks_exact(4).any(|px| px[3] > 200));
        assert!(frame.xhot > 0 && frame.yhot > 0);
    }
}
