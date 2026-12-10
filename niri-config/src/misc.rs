use crate::appearance::{Color, WorkspaceShadow, WorkspaceShadowPart, DEFAULT_BACKDROP_COLOR};
use crate::utils::{Flag, MergeWith};
use crate::FloatOrInt;

#[derive(knuffel::Decode, Debug, Clone, PartialEq, Eq)]
pub struct SpawnAtStartup {
    #[knuffel(arguments)]
    pub command: Vec<String>,
}

#[derive(knuffel::Decode, Debug, Clone, PartialEq, Eq)]
pub struct SpawnShAtStartup {
    #[knuffel(argument)]
    pub command: String,
}

#[derive(knuffel::DecodeScalar, Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum ShakeSensitivity {
    Low,
    #[default]
    Normal,
    High,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ShakeToFind {
    pub on: bool,
    pub zoom: f64,
    pub sensitivity: ShakeSensitivity,
    pub grow_ms: u32,
    pub hold_ms: u32,
    pub shrink_ms: u32,
    pub pixelated: bool,
}

impl Default for ShakeToFind {
    fn default() -> Self {
        Self {
            on: false,
            zoom: 3.5,
            sensitivity: ShakeSensitivity::Normal,
            grow_ms: 150,
            hold_ms: 650,
            shrink_ms: 240,
            pixelated: false,
        }
    }
}

#[derive(knuffel::Decode, Debug, Default, Clone, Copy, PartialEq)]
pub struct ShakeToFindPart {
    #[knuffel(child)]
    pub off: bool,
    #[knuffel(child)]
    pub on: bool,
    #[knuffel(child, unwrap(argument))]
    pub zoom: Option<FloatOrInt<1, 8>>,
    #[knuffel(child, unwrap(argument))]
    pub sensitivity: Option<ShakeSensitivity>,
    #[knuffel(child, unwrap(argument))]
    pub grow_ms: Option<u32>,
    #[knuffel(child, unwrap(argument))]
    pub hold_ms: Option<u32>,
    #[knuffel(child, unwrap(argument))]
    pub shrink_ms: Option<u32>,
    #[knuffel(child)]
    pub pixelated: Option<Flag>,
}

impl MergeWith<ShakeToFindPart> for ShakeToFind {
    fn merge_with(&mut self, part: &ShakeToFindPart) {
        self.on = !part.off;
        if part.on {
            self.on = true;
        }
        merge!((self, part), zoom, pixelated);
        merge_clone!((self, part), sensitivity, grow_ms, hold_ms, shrink_ms);
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CursorFx {
    pub on: bool,
    pub size: f64,
    pub sway: f64,
    pub bounce: f64,
    pub shadow: f64,
    pub shadow_dist: f64,
    pub ripple_color: Color,
    pub ripple: f64,
    pub pop: f64,
    pub pixelated: bool,
    pub disable_in_fullscreen: bool,
}

impl Default for CursorFx {
    fn default() -> Self {
        Self {
            on: false,
            size: 1.,
            sway: 1.,
            bounce: 1.,
            shadow: 0.6,
            shadow_dist: 1.,
            ripple_color: Color::new_unpremul(1., 1., 1., 1.),
            ripple: 1.,
            pop: 1.,
            pixelated: false,
            disable_in_fullscreen: true,
        }
    }
}

#[derive(knuffel::Decode, Debug, Default, Clone, Copy, PartialEq)]
pub struct CursorFxPart {
    #[knuffel(child)]
    pub off: bool,
    #[knuffel(child)]
    pub on: bool,
    #[knuffel(child, unwrap(argument))]
    pub size: Option<FloatOrInt<0, 4>>,
    #[knuffel(child, unwrap(argument))]
    pub sway: Option<FloatOrInt<0, 3>>,
    #[knuffel(child, unwrap(argument))]
    pub bounce: Option<FloatOrInt<0, 3>>,
    #[knuffel(child, unwrap(argument))]
    pub shadow: Option<FloatOrInt<0, 3>>,
    #[knuffel(child, unwrap(argument))]
    pub shadow_dist: Option<FloatOrInt<0, 3>>,
    #[knuffel(child)]
    pub ripple_color: Option<Color>,
    #[knuffel(child, unwrap(argument))]
    pub ripple: Option<FloatOrInt<0, 3>>,
    #[knuffel(child, unwrap(argument))]
    pub pop: Option<FloatOrInt<0, 3>>,
    #[knuffel(child)]
    pub pixelated: Option<Flag>,
    #[knuffel(child, unwrap(argument))]
    pub disable_in_fullscreen: Option<bool>,
}

impl MergeWith<CursorFxPart> for CursorFx {
    fn merge_with(&mut self, part: &CursorFxPart) {
        self.on = !part.off;
        if part.on {
            self.on = true;
        }
        merge!(
            (self, part),
            size,
            sway,
            bounce,
            shadow,
            shadow_dist,
            ripple,
            pop,
            pixelated
        );
        merge_clone!((self, part), ripple_color, disable_in_fullscreen);
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CursorCamera {
    pub allowed: bool,
    pub zoom: f64,
    pub smooth: f64,
    pub blur: f64,
}

impl Default for CursorCamera {
    fn default() -> Self {
        Self {
            allowed: true,
            zoom: 2.0,
            smooth: 1.0,
            blur: 0.8,
        }
    }
}

#[derive(knuffel::Decode, Debug, Default, Clone, Copy, PartialEq)]
pub struct CursorCameraPart {
    #[knuffel(child)]
    pub off: bool,
    #[knuffel(child)]
    pub on: bool,
    #[knuffel(child, unwrap(argument))]
    pub zoom: Option<FloatOrInt<1, 5>>,
    #[knuffel(child, unwrap(argument))]
    pub smooth: Option<FloatOrInt<0, 3>>,
    #[knuffel(child, unwrap(argument))]
    pub blur: Option<FloatOrInt<0, 3>>,
}

impl MergeWith<CursorCameraPart> for CursorCamera {
    fn merge_with(&mut self, part: &CursorCameraPart) {
        if part.off {
            self.allowed = false;
        }
        if part.on {
            self.allowed = true;
        }
        merge!((self, part), zoom, smooth, blur);
    }
}

#[derive(Debug, PartialEq)]
pub struct Cursor {
    pub xcursor_theme: String,
    pub xcursor_size: u8,
    pub hide_when_typing: bool,
    pub hide_after_inactive_ms: Option<u32>,
    pub shake_to_find: ShakeToFind,
    pub fx: CursorFx,
    pub camera: CursorCamera,
}

impl Default for Cursor {
    fn default() -> Self {
        Self {
            xcursor_theme: String::from("default"),
            xcursor_size: 24,
            hide_when_typing: false,
            hide_after_inactive_ms: None,
            shake_to_find: ShakeToFind::default(),
            fx: CursorFx::default(),
            camera: CursorCamera::default(),
        }
    }
}

#[derive(knuffel::Decode, Debug, PartialEq)]
pub struct CursorPart {
    #[knuffel(child, unwrap(argument))]
    pub xcursor_theme: Option<String>,
    #[knuffel(child, unwrap(argument))]
    pub xcursor_size: Option<u8>,
    #[knuffel(child)]
    pub hide_when_typing: Option<Flag>,
    #[knuffel(child, unwrap(argument))]
    pub hide_after_inactive_ms: Option<u32>,
    #[knuffel(child)]
    pub shake_to_find: Option<ShakeToFindPart>,
    #[knuffel(child)]
    pub fx: Option<CursorFxPart>,
    #[knuffel(child)]
    pub camera: Option<CursorCameraPart>,
}

impl MergeWith<CursorPart> for Cursor {
    fn merge_with(&mut self, part: &CursorPart) {
        merge_clone!((self, part), xcursor_theme, xcursor_size);
        merge!((self, part), hide_when_typing, shake_to_find, fx, camera);
        merge_clone_opt!((self, part), hide_after_inactive_ms);
    }
}

#[derive(knuffel::Decode, Debug, Clone, PartialEq)]
pub struct ScreenshotPath(#[knuffel(argument)] pub Option<String>);

impl Default for ScreenshotPath {
    fn default() -> Self {
        Self(Some(String::from(
            "~/Pictures/Screenshots/Screenshot from %Y-%m-%d %H-%M-%S.png",
        )))
    }
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct HotkeyOverlay {
    pub skip_at_startup: bool,
    pub hide_not_bound: bool,
}

#[derive(knuffel::Decode, Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct HotkeyOverlayPart {
    #[knuffel(child)]
    pub skip_at_startup: Option<Flag>,
    #[knuffel(child)]
    pub hide_not_bound: Option<Flag>,
}

impl MergeWith<HotkeyOverlayPart> for HotkeyOverlay {
    fn merge_with(&mut self, part: &HotkeyOverlayPart) {
        merge!((self, part), skip_at_startup, hide_not_bound);
    }
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct ConfigNotification {
    pub disable_failed: bool,
}

#[derive(knuffel::Decode, Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct ConfigNotificationPart {
    #[knuffel(child)]
    pub disable_failed: Option<Flag>,
}

impl MergeWith<ConfigNotificationPart> for ConfigNotification {
    fn merge_with(&mut self, part: &ConfigNotificationPart) {
        merge!((self, part), disable_failed);
    }
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct Clipboard {
    pub disable_primary: bool,
    pub keep_after_exit: bool,
}

#[derive(knuffel::Decode, Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct ClipboardPart {
    #[knuffel(child)]
    pub disable_primary: Option<Flag>,
    #[knuffel(child)]
    pub keep_after_exit: Option<Flag>,
}

impl MergeWith<ClipboardPart> for Clipboard {
    fn merge_with(&mut self, part: &ClipboardPart) {
        merge!((self, part), disable_primary, keep_after_exit);
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Overview {
    pub zoom: f64,
    pub backdrop_color: Color,
    pub workspace_shadow: WorkspaceShadow,
}

impl Default for Overview {
    fn default() -> Self {
        Self {
            zoom: 0.5,
            backdrop_color: DEFAULT_BACKDROP_COLOR,
            workspace_shadow: WorkspaceShadow::default(),
        }
    }
}

#[derive(knuffel::Decode, Debug, Clone, Copy, PartialEq)]
pub struct OverviewPart {
    #[knuffel(child, unwrap(argument))]
    pub zoom: Option<FloatOrInt<0, 1>>,
    #[knuffel(child)]
    pub backdrop_color: Option<Color>,
    #[knuffel(child)]
    pub workspace_shadow: Option<WorkspaceShadowPart>,
}

impl MergeWith<OverviewPart> for Overview {
    fn merge_with(&mut self, part: &OverviewPart) {
        merge!((self, part), zoom, workspace_shadow);
        merge_clone!((self, part), backdrop_color);
    }
}

#[derive(knuffel::Decode, Debug, Default, Clone, PartialEq, Eq)]
pub struct Environment(#[knuffel(children)] pub Vec<EnvironmentVariable>);

#[derive(knuffel::Decode, Debug, Clone, PartialEq, Eq)]
pub struct EnvironmentVariable {
    #[knuffel(node_name)]
    pub name: String,
    #[knuffel(argument)]
    pub value: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct XwaylandSatellite {
    pub off: bool,
    pub path: String,
}

impl Default for XwaylandSatellite {
    fn default() -> Self {
        Self {
            off: false,
            path: String::from("xwayland-satellite"),
        }
    }
}

#[derive(knuffel::Decode, Debug, Clone, PartialEq, Eq)]
pub struct XwaylandSatellitePart {
    #[knuffel(child)]
    pub off: bool,
    #[knuffel(child)]
    pub on: bool,
    #[knuffel(child, unwrap(argument))]
    pub path: Option<String>,
}

impl MergeWith<XwaylandSatellitePart> for XwaylandSatellite {
    fn merge_with(&mut self, part: &XwaylandSatellitePart) {
        self.off |= part.off;
        if part.on {
            self.off = false;
        }

        merge_clone!((self, part), path);
    }
}
