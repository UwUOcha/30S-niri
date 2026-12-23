pub mod drm;
pub mod math;

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

pub use drm::{
    HdrStaticMetadataInfo, HDMI_EOTF_BT_2100_HLG, HDMI_EOTF_SMPTE_ST2084,
    HDMI_EOTF_TRADITIONAL_GAMMA_SDR,
};
use glam::{Mat3, Vec3};
pub use math::{
    bradford_adaptation_matrix, bt2390_eetf, gamma22_eotf, gamma22_oetf, pq_eotf, pq_oetf,
    rgb_to_rgb_matrix, srgb_eotf, srgb_oetf, Chromaticity, Primaries, PQ_MAX_NITS,
};
use smithay::backend::allocator::Fourcc;
use smithay::backend::drm::compositor::CursorColorTransform;
use smithay::backend::renderer::element::scanout_color::{PlaneColorTransform, PlaneEotf};
use smithay::backend::renderer::Color32F;

/// ITU-R BT.2408 standard SDR reference white in HDR environments (cd/m²).
pub const BT2408_REFERENCE_WHITE_NITS: f32 = 203.0;
/// Standard sRGB / Windows scRGB reference white (cd/m²).
pub const SRGB_REFERENCE_WHITE_NITS: f32 = 80.0;
/// Default HDR peak fallback when neither config nor EDID specifies a peak luminance.
pub const DEFAULT_HDR_MAX_LUMINANCE: f32 = 400.0;

/// Divisor paired with NVIDIA's logarithmic PQ VSS OLUT (`NV_CRTC_REGAMMA_TF = PQ` +
/// `NV_CRTC_REGAMMA_LUT`) when encoding linear SDR `[0, 1]`.
///
/// `1 / (512 / 31) = 31/512` lands on an exact VSS knot whose PQ code is a multiple of 64/65535,
/// giving < 0.25/1023 error across the full 10-bit range (including dark OLED codes 1..10/255
/// where a uniform 1024-entry LUT crushes shadows by > 3/255).
pub const SDR_CRTC_PQ_DIVISOR: f64 = 512.0 / 31.0;

fn sample_gamma_ramp_channel(channel: &[u16], y: f64) -> u16 {
    if channel.is_empty() {
        return (y.clamp(0.0, 1.0) * 65535.0).round() as u16;
    }
    if channel.len() == 1 {
        return channel[0];
    }
    let pos = y.clamp(0.0, 1.0) * (channel.len() - 1) as f64;
    let lo = (pos.floor() as usize).min(channel.len() - 1);
    let hi = (lo + 1).min(channel.len() - 1);
    let t = pos - lo as f64;
    let v = f64::from(channel[lo]) * (1.0 - t) + f64::from(channel[hi]) * t;
    v.round().clamp(0.0, 65535.0) as u16
}

fn is_identity_plane_matrix(m: &[f64; 12]) -> bool {
    const ID: [f64; 12] = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0];
    m.iter().zip(ID.iter()).all(|(a, b)| (a - b).abs() < 1e-5)
}

static NEXT_IMAGE_DESCRIPTION_ID: AtomicU64 = AtomicU64::new(1);

/// Globally unique, non-zero identifier for a `wp_image_description_v1`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ImageDescriptionId(u64);

impl ImageDescriptionId {
    pub fn next() -> Self {
        Self(NEXT_IMAGE_DESCRIPTION_ID.fetch_add(1, Ordering::Relaxed))
    }

    pub fn get(self) -> u64 {
        self.0
    }
}

/// Named primaries corresponding to `wp_color_manager_v1::Primaries`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum NamedPrimaries {
    Srgb,
    PalM,
    Pal,
    Ntsc,
    GenericFilm,
    Bt2020,
    Cie1931Xyz,
    DciP3,
    DisplayP3,
    AdobeRgb,
}

impl NamedPrimaries {
    pub const fn to_primaries(self) -> Primaries {
        match self {
            Self::Srgb => Primaries::SRGB,
            Self::PalM => Primaries::PAL_M,
            Self::Pal => Primaries::PAL,
            Self::Ntsc => Primaries::NTSC,
            Self::GenericFilm => Primaries::GENERIC_FILM,
            Self::Bt2020 => Primaries::BT2020,
            Self::Cie1931Xyz => Primaries::CIE1931_XYZ,
            Self::DciP3 => Primaries::DCI_P3,
            Self::DisplayP3 => Primaries::DISPLAY_P3,
            Self::AdobeRgb => Primaries::ADOBE_RGB,
        }
    }
}

/// Transfer function corresponding to `wp_color_manager_v1::TransferFunction` plus `set_tf_power`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum TransferFunction {
    /// Pure power 2.2 (default SDR display EOTF).
    Gamma22,
    /// Pure power 2.8.
    Gamma28,
    /// Extended linear (`ext_linear`, signed/unclamped).
    ExtLinear,
    /// SMPTE ST 2084 PQ (perceptual quantizer, 0..10000 cd/m²).
    St2084Pq,
    /// ITU-R BT.2100 HLG (Hybrid Log-Gamma).
    Hlg,
    /// IEC 61966-2-1 two-piece sRGB curve (`compound_power_2_4` / legacy `srgb`).
    CompoundPower24,
    /// Extended two-piece sRGB curve (`ext_srgb`, mirrored for negative values).
    ExtCompoundPower24,
    /// ITU-R BT.1886 (gamma 2.4 with black/white luminance parameters).
    Bt1886,
    /// SMPTE 240M.
    St240,
    /// Log 100:1.
    Log100,
    /// Log 316.22777:1.
    Log316,
    /// IEC 61966-2-4 xvYCC.
    Xvycc,
    /// SMPTE ST 428-1.
    St428,
    /// Arbitrary power function `x^p` (`1.0 <= p <= 10.0`).
    Power(f32),
}

impl TransferFunction {
    /// Integer ID matching `color_common.glsl` `TF_*` constants.
    pub fn shader_id(self) -> i32 {
        match self {
            Self::Gamma22 => 0,
            Self::Gamma28 => 1,
            Self::ExtLinear => 2,
            Self::St2084Pq => 3,
            Self::Hlg => 4,
            Self::CompoundPower24 => 5,
            Self::ExtCompoundPower24 => 6,
            Self::Bt1886 => 7,
            Self::St240 => 8,
            Self::Log100 => 9,
            Self::Log316 => 10,
            Self::Xvycc => 11,
            Self::St428 => 12,
            Self::Power(_) => 13,
        }
    }

    pub fn power_exponent(self) -> f32 {
        match self {
            Self::Power(p) => p,
            Self::Gamma22 => 2.2,
            Self::Gamma28 => 2.8,
            _ => 2.2,
        }
    }

    /// Default primary luminance range `(min, max, reference)` per `wp-color-management-v1`.
    pub fn default_luminances(self) -> Luminances {
        match self {
            Self::St2084Pq => Luminances {
                min: 0.005,
                max: 10000.0,
                reference: BT2408_REFERENCE_WHITE_NITS,
            },
            Self::Hlg => Luminances {
                min: 0.005,
                max: 1000.0,
                reference: BT2408_REFERENCE_WHITE_NITS,
            },
            Self::ExtLinear | Self::ExtCompoundPower24 => Luminances {
                min: 0.0,
                max: SRGB_REFERENCE_WHITE_NITS,
                reference: SRGB_REFERENCE_WHITE_NITS,
            },
            Self::Bt1886 => Luminances {
                min: 0.01,
                max: 100.0,
                reference: 100.0,
            },
            Self::St428 => Luminances {
                min: 0.0,
                max: 48.0,
                reference: 48.0,
            },
            _ => Luminances {
                min: 0.2,
                max: SRGB_REFERENCE_WHITE_NITS,
                reference: SRGB_REFERENCE_WHITE_NITS,
            },
        }
    }

    pub fn allows_extended_range(self) -> bool {
        matches!(
            self,
            Self::ExtLinear | Self::ExtCompoundPower24 | Self::Xvycc
        )
    }
}

/// Primary luminance range of an image description (in cd/m²).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Luminances {
    pub min: f32,
    pub max: f32,
    pub reference: f32,
}

/// Target mastering display and content light level metadata (in cd/m²).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct MasteringMetadata {
    pub primaries: Option<Primaries>,
    pub min_luminance: Option<f32>,
    pub max_luminance: Option<f32>,
    pub max_cll: Option<f32>,
    pub max_fall: Option<f32>,
}

/// Rendering intent from `wp_color_manager_v1::RenderIntent`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum RenderIntent {
    #[default]
    Perceptual,
    Relative,
    Saturation,
    Absolute,
    RelativeBpc,
    AbsoluteNoAdaptation,
}

/// Special Windows-compatible HDR presets from `wp_color_manager_v1`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum WindowsEncoding {
    #[default]
    None,
    ScRgb,
    Bt2100,
}

/// Complete immutable color image description (`wp_image_description_v1`).
#[derive(Debug, Clone, PartialEq)]
pub struct ImageDescription {
    pub id: ImageDescriptionId,
    pub primaries: Primaries,
    pub named_primaries: Option<NamedPrimaries>,
    pub tf: TransferFunction,
    pub luminances: Luminances,
    pub luminances_explicit: bool,
    pub mastering: MasteringMetadata,
    pub windows_encoding: WindowsEncoding,
}

impl ImageDescription {
    pub fn sdr_default(tf: TransferFunction) -> Self {
        Self {
            id: ImageDescriptionId::next(),
            primaries: Primaries::SRGB,
            named_primaries: Some(NamedPrimaries::Srgb),
            tf,
            luminances: tf.default_luminances(),
            luminances_explicit: false,
            mastering: MasteringMetadata::default(),
            windows_encoding: WindowsEncoding::None,
        }
    }

    pub fn windows_scrgb() -> Self {
        Self {
            id: ImageDescriptionId::next(),
            primaries: Primaries::SRGB,
            named_primaries: Some(NamedPrimaries::Srgb),
            tf: TransferFunction::ExtLinear,
            luminances: Luminances {
                min: 0.0,
                max: 10000.0,
                reference: SRGB_REFERENCE_WHITE_NITS,
            },
            luminances_explicit: false,
            mastering: MasteringMetadata::default(),
            windows_encoding: WindowsEncoding::ScRgb,
        }
    }

    pub fn windows_bt2100() -> Self {
        Self {
            id: ImageDescriptionId::next(),
            primaries: Primaries::BT2020,
            named_primaries: Some(NamedPrimaries::Bt2020),
            tf: TransferFunction::St2084Pq,
            luminances: TransferFunction::St2084Pq.default_luminances(),
            luminances_explicit: false,
            mastering: MasteringMetadata::default(),
            windows_encoding: WindowsEncoding::Bt2100,
        }
    }

    /// True if this image description represents HDR content (should trigger Auto-HDR
    /// and be decoded at optical HDR luminance rather than SDR desktop white).
    pub fn is_hdr_content(&self) -> bool {
        if matches!(
            self.windows_encoding,
            WindowsEncoding::ScRgb | WindowsEncoding::Bt2100
        ) {
            return true;
        }
        if matches!(self.tf, TransferFunction::St2084Pq | TransferFunction::Hlg) {
            return true;
        }
        if self.tf.allows_extended_range() {
            if self.luminances.max > self.luminances.reference * 1.15 {
                return true;
            }
            if self
                .mastering
                .max_luminance
                .is_some_and(|m| m > self.luminances.reference * 1.15)
            {
                return true;
            }
            if self
                .mastering
                .max_cll
                .is_some_and(|m| m > self.luminances.reference * 1.15)
            {
                return true;
            }
        }
        self.luminances.max > self.luminances.reference * 1.25
    }

    /// True if primaries differ meaningfully from standard sRGB / BT.709.
    pub fn is_wide_color_gamut(&self) -> bool {
        !self.primaries.approx_eq(&Primaries::SRGB, 1e-4)
    }

    /// Effective content peak luminance in cd/m² for tone-mapping decisions.
    ///
    /// Crucially, for bare PQ (`st2084_pq`) with no mastering metadata and default 10000-nit
    /// container ceiling (e.g. mpv / libplacebo outputting already-tonemapped PQ), this returns
    /// `None` so an HDR output passes optical nits through 1:1 without double tone-mapping.
    pub fn effective_content_peak_nits(&self) -> Option<f32> {
        if let Some(max_cll) = self.mastering.max_cll.filter(|&v| v > 0.0 && v.is_finite()) {
            return Some(max_cll);
        }
        if let Some(max_m) = self
            .mastering
            .max_luminance
            .filter(|&v| v > 0.0 && v.is_finite())
        {
            return Some(max_m);
        }
        match self.tf {
            TransferFunction::St2084Pq => {
                if self.luminances_explicit && self.luminances.max < 9999.0 {
                    Some(self.luminances.max)
                } else {
                    None
                }
            }
            TransferFunction::Hlg => Some(self.luminances.max.max(1000.0)),
            TransferFunction::ExtLinear | TransferFunction::ExtCompoundPower24 => {
                if self.luminances_explicit {
                    Some(self.luminances.max)
                } else {
                    None
                }
            }
            _ => Some(self.luminances.max),
        }
    }

    /// Effective content minimum luminance in cd/m².
    pub fn effective_content_min_nits(&self) -> f32 {
        self.mastering
            .min_luminance
            .unwrap_or(self.luminances.min)
            .max(0.0)
    }
}

/// Alpha mode from `wp_color_representation_surface_v1::AlphaMode`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum AlphaMode {
    #[default]
    PremultipliedElectrical,
    PremultipliedOptical,
    Straight,
}

impl AlphaMode {
    pub fn shader_id(self) -> i32 {
        match self {
            Self::PremultipliedElectrical => 0,
            Self::PremultipliedOptical => 1,
            Self::Straight => 2,
        }
    }
}

/// Color coefficients from `wp_color_representation_surface_v1::Coefficients`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum ColorCoefficients {
    #[default]
    Identity,
    Bt709,
    Fcc,
    Bt601,
    Smpte240,
    Bt2020,
    Bt2020Cl,
    Ictcp,
}

/// Color range from `wp_color_representation_surface_v1::Range`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum ColorRange {
    #[default]
    Full,
    Limited,
}

/// Chroma location from `wp_color_representation_surface_v1::ChromaLocation`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum ChromaLocation {
    #[default]
    None,
    Type0,
    Type1,
    Type2,
    Type3,
    Type4,
    Type5,
}

/// Surface buffer encoding metadata from `wp_color_representation_surface_v1`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct ColorRepresentation {
    pub alpha_mode: AlphaMode,
    pub coefficients: ColorCoefficients,
    pub range: ColorRange,
    pub chroma_location: ChromaLocation,
}

impl ColorRepresentation {
    pub fn is_default(&self) -> bool {
        self.alpha_mode == AlphaMode::PremultipliedElectrical
            && self.coefficients == ColorCoefficients::Identity
            && self.range == ColorRange::Full
    }

    /// Whether the color shader has decoding work for this encoding.
    ///
    /// A YCbCr buffer arrives already converted to full-range RGB by the import (EGL YUV
    /// hints), so only its alpha mode is left to the shader.
    pub fn needs_shader(&self, yuv_buffer: bool) -> bool {
        self.alpha_mode != AlphaMode::PremultipliedElectrical
            || (!yuv_buffer && self.range == ColorRange::Limited)
    }

    /// Whether a KMS plane shows a buffer with this encoding as composition would.
    ///
    /// Planes blend premultiplied alpha. They apply the YCbCr matrix and range of a YCbCr
    /// buffer themselves (`COLOR_ENCODING` / `COLOR_RANGE`), but have no range control for RGB.
    pub fn scanout_compatible(&self, yuv_buffer: bool) -> bool {
        self.alpha_mode == AlphaMode::PremultipliedElectrical
            && (yuv_buffer
                || (self.coefficients == ColorCoefficients::Identity
                    && self.range == ColorRange::Full))
    }
}

/// Combined committed color state attached to a `wl_surface`.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct SurfaceColorState {
    pub image_description: Option<Arc<ImageDescription>>,
    pub render_intent: RenderIntent,
    pub representation: ColorRepresentation,
    /// The current buffer is a YCbCr dmabuf (converted to RGB on import or by the plane).
    pub yuv_buffer: bool,
}

impl SurfaceColorState {
    pub fn is_hdr(&self) -> bool {
        self.image_description
            .as_ref()
            .is_some_and(|d| d.is_hdr_content())
    }

    pub fn needs_color_pipeline(&self) -> bool {
        self.image_description.is_some() || self.representation.needs_shader(self.yuv_buffer)
    }
}

/// SDR EOTF selection for untagged / standard SDR content.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum SdrEotf {
    /// Pure gamma 2.2 (recommended for OLED — avoids lifted dark greys).
    #[default]
    Gamma22,
    /// IEC 61966-2-1 two-piece sRGB curve.
    Srgb,
}

impl SdrEotf {
    pub fn transfer_function(self) -> TransferFunction {
        match self {
            Self::Gamma22 => TransferFunction::Gamma22,
            Self::Srgb => TransferFunction::CompoundPower24,
        }
    }
}

/// EDID colorimetry & HDR capabilities parsed via `libdisplay-info` 0.3.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct EdidColorCaps {
    pub hdr_type1: bool,
    pub hdr_pq: bool,
    pub hdr_hlg: bool,
    pub bt2020_rgb: bool,
    pub bt2020_ycc: bool,
    pub desired_max_luminance: Option<f32>,
    pub desired_max_fall: Option<f32>,
    pub desired_min_luminance: Option<f32>,
    pub default_primaries: Option<Primaries>,
    pub default_gamma: Option<f32>,
}

impl EdidColorCaps {
    pub fn from_edid(edid: &[u8]) -> Option<Self> {
        // The 0.4 safe wrapper still gates these getters on legacy ABI features.
        use libdisplay_info_sys::v0_4::info as di;

        // SAFETY: parse_edid reads only the supplied slice. Copy the metadata
        // owned by di_info before destroying it; none of the copies hold pointers.
        let (hdr, colorimetry, prim, gamma) = unsafe {
            let info = di::di_info_parse_edid(edid.as_ptr().cast(), edid.len());
            if info.is_null() {
                return None;
            }
            let hdr = di::di_info_get_hdr_static_metadata(info).as_ref().copied();
            let colorimetry = di::di_info_get_supported_signal_colorimetry(info)
                .as_ref()
                .copied();
            let prim = di::di_info_get_default_color_primaries(info).as_ref().copied();
            let gamma = di::di_info_get_default_gamma(info);
            di::di_info_destroy(info);
            (hdr?, colorimetry?, prim?, gamma)
        };
        let default_gamma = (gamma != 0.).then_some(gamma);

        let default_primaries = if prim.has_primaries && prim.has_default_white_point {
            let candidate = Primaries {
                r: Chromaticity::new(prim.primary[0].x as f64, prim.primary[0].y as f64),
                g: Chromaticity::new(prim.primary[1].x as f64, prim.primary[1].y as f64),
                b: Chromaticity::new(prim.primary[2].x as f64, prim.primary[2].y as f64),
                w: Chromaticity::new(prim.default_white.x as f64, prim.default_white.y as f64),
            };
            candidate.is_valid().then_some(candidate)
        } else {
            None
        };

        let positive = |v: f32| (v.is_finite() && v > 0.0).then_some(v);
        let non_neg = |v: f32| (v.is_finite() && v >= 0.0).then_some(v);

        // CTA-861 sets desired_content_min_luminance to 0.0 both when genuinely 0 (OLED)
        // and when absent; only keep it when HDR Type 1 is present.
        let desired_min_luminance = if hdr.type1 {
            non_neg(hdr.desired_content_min_luminance)
        } else {
            None
        };

        Some(Self {
            hdr_type1: hdr.type1,
            hdr_pq: hdr.pq,
            hdr_hlg: hdr.hlg,
            bt2020_rgb: colorimetry.bt2020_rgb,
            bt2020_ycc: colorimetry.bt2020_ycc,
            desired_max_luminance: positive(hdr.desired_content_max_luminance),
            desired_max_fall: positive(hdr.desired_content_max_frame_avg_luminance),
            desired_min_luminance,
            default_primaries,
            default_gamma,
        })
    }
}

/// Hardware DRM + EDID color capabilities of an output connector.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct OutputColorCapabilities {
    pub edid: EdidColorCaps,
    /// Connector DRM `Colorspace` enum value for `BT2020_RGB` (or DP `RGB_Wide_Fixed`).
    pub colorspace_bt2020_rgb: Option<u64>,
    /// Connector DRM `Colorspace` enum value for `Default`.
    pub colorspace_default: Option<u64>,
    /// Connector supports `HDR_OUTPUT_METADATA` blob property.
    pub has_hdr_metadata_prop: bool,
    /// Connector supports 10-bit+ output (or has no restriction blocking 10-bit).
    pub max_bpc_supported: Option<u8>,
}

impl OutputColorCapabilities {
    /// True if both the display EDID and DRM connector support HDR10 (PQ + BT.2020).
    pub fn supports_hdr(&self) -> bool {
        let edid_hdr = self.edid.hdr_pq && self.edid.hdr_type1;
        let drm_hdr = self.has_hdr_metadata_prop && self.colorspace_bt2020_rgb.is_some();
        edid_hdr && drm_hdr
    }
}

/// Resolved color configuration & live wire state for an output.
#[derive(Debug, Clone, PartialEq)]
pub struct OutputColorState {
    pub hdr_supported: bool,
    pub hdr_active: bool,
    /// Target primaries of the compositor scene and wire output (`BT2020` in HDR, `SRGB` in SDR).
    pub target_primaries: Primaries,
    /// Panel peak luminance in cd/m² (e.g. 1000.0 for G93SD).
    pub max_luminance: f32,
    /// Panel minimum luminance in cd/m² (0.0 for OLED).
    pub min_luminance: f32,
    /// Panel sustained full-screen luminance in cd/m².
    pub max_fall: f32,
    /// Target SDR paper white in HDR mode (cd/m², e.g. 100.0 for OLED comfort or 203.0 BT.2408).
    pub sdr_max_luminance: f32,
    /// Black floor for SDR content in HDR mode (cd/m², default 0.0 for OLED).
    pub sdr_min_luminance: f32,
    /// EOTF applied to untagged SDR content.
    pub sdr_eotf: SdrEotf,
    /// Perceptual Oklab chroma multiplier for SDR content (`1.0` = neutral).
    pub sdr_saturation: f32,
    /// Whether TPDF IGN dithering is enabled in the output finalize pass.
    pub dithering: bool,
    /// Always use the linear FP16 compositing pipeline in SDR (native panel gamut, identity
    /// primaries matrix, static TPDF dithering + OLED black guard).
    pub linear_compositing: bool,
    /// Output swapchain bits per channel (`10` for AB30, `8` for AB24).
    pub output_bpc: u8,
    /// Linear RGB white-balance multiplier extracted from `wlr-gamma-control` when HDR suspends
    /// hardware CRTC gamma LUT.
    pub gamma_white_balance: [f32; 3],
    /// Optional dynamic HDR mastering metadata passed through from the active fullscreen HDR
    /// surface.
    pub passthrough_hdr_metadata: Option<HdrStaticMetadataInfo>,
    /// HDR encoding runs on the display engine instead of the Output Finalize pass: the linear
    /// FP16 scene is scanned out as it is, the CRTC encodes it to PQ, and planes decode directly
    /// scanned-out client buffers through their KMS color pipelines.
    pub kms_color_pipeline: bool,
    /// Current `wp_color_management_output_v1` image description.
    pub output_image_desc: Arc<ImageDescription>,
    /// Preferred `wp_color_management_surface_feedback_v1` image description.
    pub preferred_image_desc: Arc<ImageDescription>,
}

impl Default for OutputColorState {
    fn default() -> Self {
        Self::new_sdr(SdrEotf::default(), 8)
    }
}

impl OutputColorState {
    pub fn new_sdr(sdr_eotf: SdrEotf, output_bpc: u8) -> Self {
        let output_desc = Arc::new(ImageDescription::sdr_default(sdr_eotf.transfer_function()));
        Self {
            hdr_supported: false,
            hdr_active: false,
            target_primaries: Primaries::SRGB,
            max_luminance: BT2408_REFERENCE_WHITE_NITS,
            min_luminance: 0.0,
            max_fall: BT2408_REFERENCE_WHITE_NITS,
            sdr_max_luminance: BT2408_REFERENCE_WHITE_NITS,
            sdr_min_luminance: 0.0,
            sdr_eotf,
            sdr_saturation: 1.0,
            dithering: true,
            linear_compositing: false,
            output_bpc,
            gamma_white_balance: [1.0, 1.0, 1.0],
            passthrough_hdr_metadata: None,
            kms_color_pipeline: false,
            preferred_image_desc: output_desc.clone(),
            output_image_desc: output_desc,
        }
    }

    /// Reference luminance corresponding to `1.0` in the linear FP16 scene buffer.
    ///
    /// - In HDR mode: `sdr_max_luminance` (e.g. 100 nits), so SDR UI/blur/borders sit cleanly in
    ///   `[0, 1]` while 1000-nit HDR highlights reach `10.0` (well within FP16's 65504 max and with
    ///   ~40× finer precision than 10-bit PQ across darks).
    /// - In SDR mode: `BT2408_REFERENCE_WHITE_NITS` (203 nits), so SDR windows sit at `[0, 1]` and
    ///   HDR windows dragged onto an SDR monitor tone-map cleanly to `1.0`.
    pub fn scene_white_nits(&self) -> f32 {
        if self.hdr_active {
            self.sdr_max_luminance
                .clamp(10.0, self.max_luminance.max(10.0))
        } else {
            BT2408_REFERENCE_WHITE_NITS
        }
    }

    /// Effective destination peak luminance in cd/m² for tone mapping.
    ///
    /// While a fullscreen surface's mastering metadata is passed through to the display, the
    /// display tone-maps the signal against that metadata itself. The wire then has to carry the
    /// content up to its declared peak: compressing it here as well would tone-map it twice.
    pub fn target_max_nits(&self) -> f32 {
        if self.hdr_active {
            let panel = self.max_luminance.max(self.scene_white_nits());
            match self.passthrough_hdr_metadata {
                Some(meta) => panel.max(meta.peak_nits()),
                None => panel,
            }
        } else {
            // For HDR→SDR tone-mapping on an SDR display, target 203 nits (or explicit SDR max).
            BT2408_REFERENCE_WHITE_NITS
        }
    }

    /// Builds the DRM `HDR_OUTPUT_METADATA` infoframe payload when HDR is active.
    pub fn drm_hdr_metadata(&self) -> Option<HdrStaticMetadataInfo> {
        if !self.hdr_active {
            return None;
        }
        if let Some(meta) = self.passthrough_hdr_metadata {
            return Some(meta);
        }
        Some(HdrStaticMetadataInfo::pq_bt2020(
            Primaries::BT2020,
            self.min_luminance,
            self.max_luminance,
            self.max_luminance,
            self.max_fall.min(self.max_luminance),
        ))
    }

    /// Rebuilds `output_image_desc` and `preferred_image_desc` with fresh IDs whenever
    /// visible colorimetry/HDR parameters change. Returns `true` if descriptions changed.
    pub fn rebuild_image_descriptions(&mut self) -> bool {
        let new_output = if self.hdr_active {
            let ref_lum = self.sdr_max_luminance.clamp(
                self.min_luminance + 1.0,
                self.max_luminance.max(self.min_luminance + 1.0),
            );
            ImageDescription {
                id: self.output_image_desc.id,
                primaries: Primaries::BT2020,
                named_primaries: Some(NamedPrimaries::Bt2020),
                tf: TransferFunction::St2084Pq,
                luminances: Luminances {
                    min: self.min_luminance,
                    max: self.max_luminance,
                    reference: ref_lum,
                },
                luminances_explicit: true,
                mastering: MasteringMetadata {
                    primaries: Some(Primaries::BT2020),
                    min_luminance: Some(self.min_luminance),
                    max_luminance: Some(self.max_luminance),
                    max_cll: Some(self.max_luminance),
                    max_fall: Some(self.max_fall.min(self.max_luminance)),
                },
                windows_encoding: WindowsEncoding::None,
            }
        } else {
            let tf = self.sdr_eotf.transfer_function();
            let mut desc = ImageDescription::sdr_default(tf);
            desc.id = self.output_image_desc.id;
            desc.primaries = self.target_primaries;
            if self.target_primaries.approx_eq(&Primaries::SRGB, 1e-4) {
                desc.named_primaries = Some(NamedPrimaries::Srgb);
            } else {
                desc.named_primaries = None;
            }
            desc
        };

        let changed = new_output.primaries != self.output_image_desc.primaries
            || new_output.tf != self.output_image_desc.tf
            || new_output.luminances != self.output_image_desc.luminances
            || new_output.mastering != self.output_image_desc.mastering;

        if changed {
            let mut fresh = new_output;
            fresh.id = ImageDescriptionId::next();
            let arc = Arc::new(fresh);
            self.output_image_desc = arc.clone();
            self.preferred_image_desc = arc;
        }
        changed
    }

    /// Computes dynamic HDR metadata from a fullscreen HDR surface, clamped to sensible
    /// display-compatible bounds (so broken metadata cannot blank or confuse the display).
    pub fn metadata_from_surface(&self, desc: &ImageDescription) -> Option<HdrStaticMetadataInfo> {
        if !desc.is_hdr_content() {
            return None;
        }
        let primaries = desc.mastering.primaries.unwrap_or(Primaries::BT2020);
        let min_lum = desc
            .mastering
            .min_luminance
            .unwrap_or(self.min_luminance)
            .clamp(0.0, 5.0);
        let max_lum = desc
            .mastering
            .max_luminance
            .filter(|v| (100.0..=10000.0).contains(v))
            .unwrap_or(self.max_luminance);
        let max_cll = desc
            .mastering
            .max_cll
            .filter(|&v| v > 0.0 && v <= 10000.0)
            // The content reaches the wire untouched up to its mastering peak (see
            // `target_max_nits`), so without MaxCLL that peak is the best content bound.
            .unwrap_or(max_lum);
        let max_fall = desc
            .mastering
            .max_fall
            .filter(|&v| v > 0.0 && v <= max_cll)
            .unwrap_or(self.max_fall.min(max_cll));

        Some(HdrStaticMetadataInfo::pq_bt2020(
            primaries, min_lum, max_lum, max_cll, max_fall,
        ))
    }

    /// Converts an SDR sRGB `Color32F` (premultiplied electrical, as used by Niri's solid
    /// elements, borders, shadows, and clear colors) into linear FP16 target primaries
    /// (`1.0 = scene_white_nits`), premultiplied optical.
    pub fn srgb_color_to_linear_scene(&self, color: Color32F) -> Color32F {
        let [r, g, b, a] = color.components();
        if a <= 0.0 {
            return Color32F::TRANSPARENT;
        }
        let inv_a = 1.0 / a;
        let ur = (r * inv_a).clamp(0.0, 1.0) as f64;
        let ug = (g * inv_a).clamp(0.0, 1.0) as f64;
        let ub = (b * inv_a).clamp(0.0, 1.0) as f64;

        let eotf = |v: f64| match self.sdr_eotf {
            SdrEotf::Gamma22 => gamma22_eotf(v) as f32,
            SdrEotf::Srgb => srgb_eotf(v) as f32,
        };

        let mut lin = Vec3::new(eotf(ur), eotf(ug), eotf(ub));
        if self.hdr_active && self.sdr_min_luminance > 0.0 {
            let min_scale = (self.sdr_min_luminance / self.scene_white_nits()).clamp(0.0, 0.5);
            lin = lin * (1.0 - min_scale) + Vec3::splat(min_scale);
        }

        let mat = rgb_to_rgb_matrix(Primaries::SRGB, self.target_primaries, true);
        lin = (mat * lin).max(Vec3::ZERO);

        if self.adjusts_sdr_saturation() {
            const OKLAB_M2: Mat3 = Mat3::from_cols(
                Vec3::new(0.2104542553, 1.9779984951, 0.0259040371),
                Vec3::new(0.7936177850, -2.4285922050, 0.7827717662),
                Vec3::new(-0.0040720468, 0.4505937099, -0.8086757660),
            );
            const OKLAB_M2_INV: Mat3 = Mat3::from_cols(
                Vec3::new(1.0, 1.0, 1.0),
                Vec3::new(0.3963377774, -0.1055613458, -0.0894841775),
                Vec3::new(0.2158037573, -0.0638541728, -1.2914855480),
            );
            let (target_to_lms, lms_to_target) = self.target_primaries.oklab_lms_matrices();
            let lms = target_to_lms * lin;
            let signed_cbrt = |v: f32| v.signum() * v.abs().powf(1.0 / 3.0);
            let lms_p = Vec3::new(signed_cbrt(lms.x), signed_cbrt(lms.y), signed_cbrt(lms.z));
            let mut lab = OKLAB_M2 * lms_p;
            lab.y *= self.sdr_saturation;
            lab.z *= self.sdr_saturation;
            let lms_p2 = OKLAB_M2_INV * lab;
            let lms2 = lms_p2 * lms_p2 * lms_p2;
            lin = (lms_to_target * lms2).max(Vec3::ZERO);
        }

        Color32F::new(lin.x * a, lin.y * a, lin.z * a, a)
    }

    /// Packed `[sdr_eotf, sdr_min_scale, sdr_saturation, 0.0]` uniform for UI shaders
    /// (`border.frag`, `shadow.frag`, `gradient_fade.frag`, `close_epilogue.frag`).
    pub fn ui_sdr_shader_params(&self) -> [f32; 4] {
        let min_scale = if self.hdr_active && self.sdr_min_luminance > 0.0 {
            (self.sdr_min_luminance / self.scene_white_nits()).clamp(0.0, 0.5)
        } else {
            0.0
        };
        [
            self.sdr_eotf_shader_flag(),
            min_scale,
            self.sdr_saturation,
            0.0,
        ]
    }

    /// Shader flag selecting the active SDR transfer curve (`0.0` = Gamma 2.2, `1.0` = sRGB).
    pub fn sdr_eotf_shader_flag(&self) -> f32 {
        match self.sdr_eotf {
            SdrEotf::Gamma22 => 0.0,
            SdrEotf::Srgb => 1.0,
        }
    }

    /// Returns a copy of this color state tuned for capturing into a destination buffer of
    /// format `fourcc` (adjusting `output_bpc` so 10-bit buffers get 10-bit dithering and
    /// floating-point/16-bit buffers skip integer quantization dithering).
    pub fn with_capture_fourcc(&self, fourcc: Fourcc) -> Self {
        let mut out = self.clone();
        out.output_bpc = capture_bpc_for_fourcc(fourcc);
        out
    }

    /// Divisor of the CRTC PQ encoding in KMS color pipeline mode: a linear scene value of
    /// `1.0` is `scene_white_nits`, and the CRTC encodes `divisor` as 10 000 cd/m².
    pub fn crtc_pq_divisor(&self) -> f64 {
        PQ_MAX_NITS / f64::from(self.scene_white_nits().max(1.0))
    }

    /// CRTC `CTM` in KMS color pipeline mode: the white balance the Output Finalize pass would
    /// apply (night light in HDR), `None` when neutral.
    pub fn crtc_ctm(&self) -> Option<[f64; 9]> {
        let [r, g, b] = self.gamma_white_balance.map(f64::from);
        (self.gamma_white_balance != [1.0; 3]).then_some([r, 0.0, 0.0, 0.0, g, 0.0, 0.0, 0.0, b])
    }

    /// Builds a per-channel 16-bit `NV_CRTC_REGAMMA_LUT` for SDR KMS color pipeline mode.
    ///
    /// Paired with `NV_CRTC_REGAMMA_TF = PQ` and `NV_CRTC_REGAMMA_DIVISOR = SDR_CRTC_PQ_DIVISOR`,
    /// NVIDIA's driver composes this LUT over its logarithmic PQ VSS OLUT (`idx = vss >> 6`),
    /// encoding linear SDR `[0, 1]` to `self.sdr_eotf` (Gamma 2.2 or sRGB) and composing any
    /// active `wlr-gamma-control` ramp post-OETF across all planes identically.
    pub fn sdr_crtc_regamma_lut(
        &self,
        lut_size: u32,
        gamma_ramp: Option<&[u16]>,
    ) -> Arc<[[u16; 3]]> {
        let n = lut_size.max(2) as usize;
        let step_u16 = 65536.0 / n as f64;
        let ramp = gamma_ramp.filter(|r| r.len() >= 3 && r.len() % 3 == 0);
        let (r_ramp, g_ramp, b_ramp) = match ramp {
            Some(r) => {
                let s = r.len() / 3;
                (Some(&r[..s]), Some(&r[s..2 * s]), Some(&r[2 * s..]))
            }
            None => (None, None, None),
        };

        let mut lut = Vec::with_capacity(n);
        for i in 0..n {
            let u = ((i as f64 * step_u16) / 65535.0).clamp(0.0, 1.0);
            let x = ((pq_eotf(u) / PQ_MAX_NITS) * SDR_CRTC_PQ_DIVISOR).clamp(0.0, 1.0);
            let y = match self.sdr_eotf {
                SdrEotf::Gamma22 => gamma22_oetf(x),
                SdrEotf::Srgb => srgb_oetf(x),
            }
            .clamp(0.0, 1.0);
            let rgb = match (r_ramp, g_ramp, b_ramp) {
                (Some(rr), Some(gr), Some(br)) => [
                    sample_gamma_ramp_channel(rr, y),
                    sample_gamma_ramp_channel(gr, y),
                    sample_gamma_ramp_channel(br, y),
                ],
                _ => {
                    let v = (y * 65535.0).round() as u16;
                    [v, v, v]
                }
            };
            lut.push(rgb);
        }
        Arc::from(lut)
    }

    /// Hardware cursor buffer color transform for this output.
    ///
    /// Returns `None` in non-KMS SDR (cursor buffer stays raw electrical sRGB).
    /// - KMS color pipeline mode (HDR or SDR): linear target primaries (`1.0 = scene_white_nits`,
    ///   premultiplied optical), so the CRTC blends it optically and applies its regamma/CTM stage.
    /// - GPU-encoded HDR mode: ST 2084 PQ BT.2020 with white balance baked in.
    pub fn cursor_color_transform(&self) -> Option<CursorColorTransform> {
        if !self.hdr_active && !self.kms_color_pipeline {
            return None;
        }

        let srgb_eotf = self.sdr_eotf == SdrEotf::Srgb;
        let gamut_matrix = rgb_to_rgb_matrix(Primaries::SRGB, self.target_primaries, true)
            .transpose()
            .to_cols_array();
        let scene_white_nits = self.scene_white_nits();
        let min_scale = if self.hdr_active && self.sdr_min_luminance > 0.0 {
            (self.sdr_min_luminance / scene_white_nits).clamp(0.0, 0.5)
        } else {
            0.0
        };
        let (target_to_lms, lms_to_target) = self.target_primaries.oklab_lms_matrices();
        let target_to_lms = target_to_lms.transpose().to_cols_array();
        let lms_to_target = lms_to_target.transpose().to_cols_array();

        if self.kms_color_pipeline {
            Some(CursorColorTransform::Linear {
                srgb_eotf,
                gamut_matrix,
                min_scale,
                saturation: self.sdr_saturation,
                target_to_lms,
                lms_to_target,
            })
        } else {
            Some(CursorColorTransform::Pq {
                srgb_eotf,
                gamut_matrix,
                min_scale,
                saturation: self.sdr_saturation,
                target_to_lms,
                lms_to_target,
                white_balance: self.gamma_white_balance,
                scene_white_nits,
                max_nits: self.target_max_nits(),
            })
        }
    }

    /// The transform a KMS plane has to apply to a surface buffer in KMS color pipeline mode so it
    /// lands in the linear scene exactly like composition would put it there (see
    /// [`SurfaceShaderColorParams::compute`]). `None` when the plane cannot do it: tone mapping,
    /// wide-gamut SDR compression, saturation adjustment, alpha modes other than premultiplied
    /// electrical, or transfer functions without a plane equivalent.
    pub fn plane_color_transform(
        &self,
        surface: Option<&SurfaceColorState>,
    ) -> Option<PlaneColorTransform> {
        if !self.kms_color_pipeline {
            return None;
        }

        let rep = surface.map(|s| s.representation).unwrap_or_default();
        let yuv_buffer = surface.is_some_and(|s| s.yuv_buffer);
        if rep.alpha_mode != AlphaMode::PremultipliedElectrical {
            return None;
        }
        // The plane converts YCbCr itself; for RGB only full range or a range expansion works.
        let pre_matrix = if yuv_buffer {
            None
        } else if rep.coefficients != ColorCoefficients::Identity {
            return None;
        } else if rep.range == ColorRange::Limited {
            let s = 255.0 / 219.0;
            let o = -16.0 / 219.0;
            Some([s, 0.0, 0.0, o, 0.0, s, 0.0, o, 0.0, 0.0, s, o])
        } else {
            None
        };

        let scene_white = f64::from(self.scene_white_nits());
        let intent = surface.map(|s| s.render_intent).unwrap_or_default();
        let adapt_white = intent != RenderIntent::AbsoluteNoAdaptation;
        let sdr_min = if self.hdr_active {
            f64::from(self.sdr_min_luminance)
        } else {
            0.0
        };

        // (source primaries, decoding, scale, offset): scene = (scale * eotf(v) + offset), in
        // linear source primaries normalized so 1.0 = scene white.
        let (primaries, eotf, scale, offset) =
            match surface.and_then(|s| s.image_description.as_deref()) {
                Some(desc) if desc.is_hdr_content() => {
                    if !self.hdr_active || self.hdr_mapping(desc).1 {
                        // HDR on SDR or content brighter than target needs GPU tone mapping.
                        return None;
                    }
                    match desc.tf {
                        TransferFunction::St2084Pq => (
                            desc.primaries,
                            Some(PlaneEotf::Pq125),
                            f64::from(SRGB_REFERENCE_WHITE_NITS) / scene_white,
                            0.0,
                        ),
                        TransferFunction::ExtLinear => (
                            desc.primaries,
                            None,
                            f64::from(desc.luminances.reference.max(1.0)) / scene_white,
                            0.0,
                        ),
                        _ => return None,
                    }
                }
                Some(desc) => {
                    if self.adjusts_sdr_saturation() {
                        return None;
                    }
                    if !self.hdr_active && !desc.primaries.approx_eq(&self.target_primaries, 1e-4) {
                        // Wide-gamut SDR on an SDR output needs soft gamut compression on the GPU.
                        return None;
                    }
                    let ref_nits = if intent == RenderIntent::Absolute && self.hdr_active {
                        f64::from(desc.luminances.reference.clamp(1.0, self.target_max_nits()))
                    } else {
                        scene_white
                    };
                    match self.sdr_source_tf(desc.tf) {
                        TransferFunction::ExtLinear => {
                            (desc.primaries, None, ref_nits / scene_white, 0.0)
                        }
                        TransferFunction::Bt1886 => {
                            let white = ref_nits.max(sdr_min + 1.0);
                            (
                                desc.primaries,
                                Some(PlaneEotf::Bt1886 {
                                    black: (sdr_min / white) as f32,
                                }),
                                white / scene_white,
                                0.0,
                            )
                        }
                        tf => (
                            desc.primaries,
                            Some(sdr_plane_eotf(tf)?),
                            (ref_nits - sdr_min) / scene_white,
                            sdr_min / scene_white,
                        ),
                    }
                }
                None => {
                    if self.adjusts_sdr_saturation() {
                        return None;
                    }
                    (
                        Primaries::SRGB,
                        Some(sdr_plane_eotf(self.sdr_eotf.transfer_function())?),
                        (scene_white - sdr_min) / scene_white,
                        sdr_min / scene_white,
                    )
                }
            };

        let gamut = rgb_to_rgb_matrix(primaries, self.target_primaries, adapt_white);
        // In SDR KMS mode the full gamma ramp is applied post-blending by the CRTC regamma LUT
        // across all planes; in HDR KMS mode CRTC CTM skips planes with pipelines so white balance
        // is folded into the plane matrix instead.
        let white_balance = if self.hdr_active {
            self.gamma_white_balance.map(f64::from)
        } else {
            [1.0; 3]
        };
        let m = plane_matrix(gamut, scale, offset, white_balance);
        let matrix = (!is_identity_plane_matrix(&m)).then_some(m);
        Some(PlaneColorTransform {
            pre_matrix,
            eotf,
            matrix,
        })
    }

    /// Returns `true` if a surface with `surface_color` can be directly scanned out onto
    /// the DRM primary plane of this output without color conversion or tone mapping.
    ///
    /// In KMS color pipeline mode this means the plane can apply the conversion
    /// ([`Self::plane_color_transform`]).
    pub fn surface_allows_direct_scanout(&self, surface_color: Option<&SurfaceColorState>) -> bool {
        if self.kms_color_pipeline {
            return self.plane_color_transform(surface_color).is_some();
        }
        if self.hdr_active && self.gamma_white_balance != [1.0; 3] {
            return false;
        }
        if !self.hdr_active && self.adjusts_sdr_saturation() {
            return false;
        }
        if surface_color.is_some_and(|s| !s.representation.scanout_compatible(s.yuv_buffer)) {
            return false;
        }
        let Some(desc) = surface_color.and_then(|s| s.image_description.as_deref()) else {
            return !self.hdr_active;
        };
        if !desc.primaries.approx_eq(&self.target_primaries, 1e-4) {
            return false;
        }

        if self.hdr_active {
            desc.tf == TransferFunction::St2084Pq && !self.hdr_mapping(desc).1
        } else {
            !desc.is_hdr_content()
                && self.sdr_source_tf(desc.tf) == self.sdr_eotf.transfer_function()
        }
    }

    pub fn adjusts_sdr_saturation(&self) -> bool {
        (self.sdr_saturation - 1.0).abs() > 1e-3
    }

    fn sdr_source_tf(&self, tf: TransferFunction) -> TransferFunction {
        if !self.hdr_active
            && tf == TransferFunction::CompoundPower24
            && self.sdr_eotf == SdrEotf::Gamma22
        {
            TransferFunction::Gamma22
        } else {
            tf
        }
    }

    /// Source peak and whether composition must tone-map it. Bare PQ on an HDR
    /// output is already display-referred; on SDR assume a 1000-nit master.
    fn hdr_mapping(&self, desc: &ImageDescription) -> (f32, bool) {
        let target = self.target_max_nits();
        match desc.effective_content_peak_nits() {
            Some(peak) => (peak, peak > target * 1.02),
            None if self.hdr_active => (target, false),
            None => (1000.0, true),
        }
    }
}

/// Plane decoding curve of a relative SDR transfer function.
fn sdr_plane_eotf(tf: TransferFunction) -> Option<PlaneEotf> {
    Some(match tf {
        TransferFunction::CompoundPower24 => PlaneEotf::Srgb,
        TransferFunction::Gamma22 => PlaneEotf::Power(2.2),
        TransferFunction::Gamma28 => PlaneEotf::Power(2.8),
        TransferFunction::Power(p) => PlaneEotf::Power(p),
        _ => return None,
    })
}

/// Row-major 3x4 `diag(white_balance) · gamut · (scale · x + offset)`.
fn plane_matrix(gamut: Mat3, scale: f64, offset: f64, white_balance: [f64; 3]) -> [f64; 12] {
    let mut m = [0.0; 12];
    for row in 0..3 {
        let mut row_sum = 0.0;
        for col in 0..3 {
            let g = f64::from(gamut.col(col)[row]);
            m[row * 4 + col] = white_balance[row] * g * scale;
            row_sum += g;
        }
        m[row * 4 + 3] = white_balance[row] * row_sum * offset;
    }
    m
}

/// GPU shader uniforms for decoding + gamut-mapping + tone-mapping a single surface into
/// the linear FP16 compositing scene (`1.0 = scene_white_nits` in `target_primaries`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SurfaceShaderColorParams {
    pub src_tf: i32,
    pub src_tf_power: f32,
    pub alpha_mode: i32,
    pub limited_range: i32,
    /// Linear source primaries → linear target primaries (column-major 3×3).
    pub gamut_matrix: [f32; 9],
    /// Linear target primaries → Oklab LMS (column-major 3×3).
    pub target_to_lms: [f32; 9],
    /// Oklab LMS → linear target primaries (column-major 3×3).
    pub lms_to_target: [f32; 9],
    /// Luminance weights of target primaries (for BT.2390 / HLG / gamut clip).
    pub target_luma_weights: [f32; 3],
    /// Luminance weights of source primaries (for HLG OOTF).
    pub src_luma_weights: [f32; 3],
    /// `[src_min_nits, src_max_nits, src_ref_nits, scene_white_nits]`.
    pub src_luminance: [f32; 4],
    /// `[dst_min_nits, dst_max_nits, sdr_saturation, flags]`
    /// where `flags` bitmask:
    /// - bit 0 (1): `is_hdr_surface` (optical nits vs SDR paper-white anchoring)
    /// - bit 1 (2): `enable_tonemap` (BT.2390 EETF + Oklab hue preservation)
    /// - bit 2 (4): `enable_gamut_compress` (soft chromaticity compression)
    pub dst_params: [f32; 4],
}

impl SurfaceShaderColorParams {
    pub fn compute(surface: Option<&SurfaceColorState>, output: &OutputColorState) -> Self {
        let scene_white = output.scene_white_nits();
        let target_max = output.target_max_nits();
        let target_min = if output.hdr_active {
            output.min_luminance
        } else {
            0.0
        };

        let rep = surface.map(|s| s.representation).unwrap_or_default();
        let yuv_buffer = surface.is_some_and(|s| s.yuv_buffer);
        let intent = surface.map(|s| s.render_intent).unwrap_or_default();
        let adapt_white = intent != RenderIntent::AbsoluteNoAdaptation;

        let (src_primaries, src_tf, is_hdr, src_min, src_max, src_ref, enable_tonemap, sat) =
            if let Some(desc) = surface.and_then(|s| s.image_description.as_ref()) {
                let is_hdr = desc.is_hdr_content();
                let src_min = desc.effective_content_min_nits();
                let src_ref = desc.luminances.reference.max(1.0);

                if is_hdr {
                    let (src_max, enable_tm) = output.hdr_mapping(desc);
                    (
                        desc.primaries,
                        desc.tf,
                        true,
                        src_min,
                        src_max,
                        src_ref,
                        enable_tm,
                        1.0,
                    )
                } else {
                    // Explicit SDR image description (e.g. sRGB or Display P3 SDR).
                    // Anchored to desktop SDR white unless Absolute rendering intent requested.
                    let sdr_min = if output.hdr_active {
                        output.sdr_min_luminance
                    } else {
                        0.0
                    };
                    let ref_nits = if intent == RenderIntent::Absolute && output.hdr_active {
                        desc.luminances.reference.clamp(1.0, target_max)
                    } else {
                        scene_white
                    };
                    // Standard SDR surfaces tagged with `compound_power_2_4` (legacy `srgb` in v1)
                    // expect 1:1 display on an SDR monitor without lifting OLED shadows by +8/255
                    // (matching `surface_allows_direct_scanout`). Map them through the output's
                    // `sdr_eotf` on SDR outputs so dark greys stay crisp and never jump when
                    // transitioning in or out of direct scanout.
                    let src_tf = output.sdr_source_tf(desc.tf);
                    (
                        desc.primaries,
                        src_tf,
                        false,
                        sdr_min,
                        ref_nits,
                        ref_nits,
                        false,
                        output.sdr_saturation,
                    )
                }
            } else {
                // Untagged SDR surface (legacy Wayland / Xwayland / UI).
                let sdr_min = if output.hdr_active {
                    output.sdr_min_luminance
                } else {
                    0.0
                };
                (
                    Primaries::SRGB,
                    output.sdr_eotf.transfer_function(),
                    false,
                    sdr_min,
                    scene_white,
                    scene_white,
                    false,
                    output.sdr_saturation,
                )
            };

        let gamut_mat = rgb_to_rgb_matrix(src_primaries, output.target_primaries, adapt_white);
        let (target_to_lms, lms_to_target) = output.target_primaries.oklab_lms_matrices();
        let needs_gamut_compress =
            !src_primaries.approx_eq(&output.target_primaries, 1e-4) && !output.hdr_active;

        let mut flags: u32 = 0;
        if is_hdr {
            flags |= 1;
        }
        if enable_tonemap {
            flags |= 2;
        }
        if needs_gamut_compress {
            flags |= 4;
        }

        Self {
            src_tf: src_tf.shader_id(),
            src_tf_power: src_tf.power_exponent(),
            alpha_mode: rep.alpha_mode.shader_id(),
            // A YCbCr buffer was range-expanded by the import already.
            limited_range: i32::from(rep.range == ColorRange::Limited && !yuv_buffer),
            gamut_matrix: gamut_mat.to_cols_array(),
            target_to_lms: target_to_lms.to_cols_array(),
            lms_to_target: lms_to_target.to_cols_array(),
            target_luma_weights: output.target_primaries.luminance_weights().to_array(),
            src_luma_weights: src_primaries.luminance_weights().to_array(),
            src_luminance: [src_min, src_max, src_ref, scene_white],
            dst_params: [target_min, target_max, sat, flags as f32],
        }
    }
}

/// GPU shader uniforms for the Output Finalize pass (linear FP16 scene → wire encoding + TPDF
/// dithering).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FinalizeShaderColorParams {
    /// Output transfer function ID: `0` = Gamma22, `3` = ST2084 PQ, `5` = sRGB piecewise.
    pub dst_tf: i32,
    /// `1.0` in FP16 linear scene corresponds to this many cd/m².
    pub scene_white_nits: f32,
    /// Panel peak clamp in cd/m² (in HDR mode).
    pub dst_max_nits: f32,
    /// Quantization step `1.0 / ((1 << output_bpc) - 1)` for TPDF dithering (`0.0` disables
    /// dithering).
    pub dither_step: f32,
    /// Linear RGB white-balance multiplier (night light in HDR).
    pub white_balance: [f32; 3],
    /// Monotonic frame counter for subtle temporal dither phase variation (static 0 when still).
    pub frame_index: f32,
}

impl FinalizeShaderColorParams {
    pub fn from_output(output: &OutputColorState, frame_index: u32) -> Self {
        let dst_tf = if output.hdr_active {
            TransferFunction::St2084Pq.shader_id()
        } else {
            output.sdr_eotf.transfer_function().shader_id()
        };

        let dither_step = if output.dithering && output.output_bpc > 0 && output.output_bpc <= 12 {
            1.0 / (((1u32 << output.output_bpc) - 1) as f32)
        } else {
            0.0
        };

        Self {
            dst_tf,
            scene_white_nits: output.scene_white_nits(),
            dst_max_nits: output.target_max_nits(),
            dither_step,
            white_balance: if output.hdr_active {
                output.gamma_white_balance
            } else {
                [1.0, 1.0, 1.0]
            },
            frame_index: (frame_index % 64) as f32,
        }
    }
}

/// Effective per-channel bit depth for a capture target pixel format.
///
/// Used by capture finalization so 10-bit integer buffers receive 10-bit TPDF dithering (`1/1023`)
/// instead of 8-bit noise (`1/255`), and FP16 / 16-bit buffers disable integer dithering (`16`).
pub fn capture_bpc_for_fourcc(fourcc: Fourcc) -> u8 {
    match fourcc {
        Fourcc::Abgr16161616f
        | Fourcc::Argb16161616f
        | Fourcc::Xbgr16161616f
        | Fourcc::Xrgb16161616f => 16,
        Fourcc::Abgr2101010
        | Fourcc::Argb2101010
        | Fourcc::Xbgr2101010
        | Fourcc::Xrgb2101010
        | Fourcc::Bgra1010102
        | Fourcc::Rgba1010102
        | Fourcc::Bgrx1010102
        | Fourcc::Rgbx1010102 => 10,
        _ => 8,
    }
}

/// Extracts an approximate linear RGB white-balance multiplier from a `wlr-gamma-control`
/// 16-bit ramp `[R_0..R_{n-1}, G_0..G_{n-1}, B_0..B_{n-1}]` so night-light tools (wlsunset,
/// gammastep, hyprsunset) continue to tint gracefully when HDR disables hardware CRTC LUT.
pub fn white_balance_from_gamma_ramp(ramp: Option<&[u16]>) -> [f32; 3] {
    let Some(ramp) = ramp else {
        return [1.0, 1.0, 1.0];
    };
    if ramp.len() < 3 || ramp.len() % 3 != 0 {
        return [1.0, 1.0, 1.0];
    }
    let size = ramp.len() / 3;
    let r = (ramp[size - 1] as f64 / 65535.0).clamp(0.05, 1.0);
    let g = (ramp[2 * size - 1] as f64 / 65535.0).clamp(0.05, 1.0);
    let b = (ramp[3 * size - 1] as f64 / 65535.0).clamp(0.05, 1.0);
    // Hardware gamma ramps are in electrical space (~gamma 2.2); convert peak endpoints to linear.
    [
        gamma22_eotf(r) as f32,
        gamma22_eotf(g) as f32,
        gamma22_eotf(b) as f32,
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mpv_bare_pq_does_not_double_tonemap_on_hdr_output() {
        let mut output = OutputColorState::new_sdr(SdrEotf::Gamma22, 10);
        output.hdr_supported = true;
        output.hdr_active = true;
        output.target_primaries = Primaries::BT2020;
        output.max_luminance = 1000.0;
        output.min_luminance = 0.0;
        output.sdr_max_luminance = 100.0;

        let mpv_desc = Arc::new(ImageDescription {
            id: ImageDescriptionId::next(),
            primaries: Primaries::BT2020,
            named_primaries: Some(NamedPrimaries::Bt2020),
            tf: TransferFunction::St2084Pq,
            luminances: TransferFunction::St2084Pq.default_luminances(),
            luminances_explicit: false,
            mastering: MasteringMetadata::default(),
            windows_encoding: WindowsEncoding::None,
        });
        let surface = SurfaceColorState {
            image_description: Some(mpv_desc),
            render_intent: RenderIntent::Perceptual,
            representation: ColorRepresentation::default(),
            yuv_buffer: false,
        };

        let params = SurfaceShaderColorParams::compute(Some(&surface), &output);
        let flags = params.dst_params[3] as u32;
        assert_eq!(flags & 1, 1, "must be marked HDR");
        assert_eq!(
            flags & 2,
            0,
            "bare PQ on HDR output must NOT double tone-map"
        );
        assert!(output.surface_allows_direct_scanout(Some(&surface)));
    }

    #[test]
    fn bright_4000_nit_hdr_tonemaps_on_1000_nit_oled_and_disables_scanout() {
        let mut output = OutputColorState::new_sdr(SdrEotf::Gamma22, 10);
        output.hdr_supported = true;
        output.hdr_active = true;
        output.target_primaries = Primaries::BT2020;
        output.max_luminance = 1000.0;
        output.min_luminance = 0.0;
        output.sdr_max_luminance = 100.0;

        let movie_desc = Arc::new(ImageDescription {
            id: ImageDescriptionId::next(),
            primaries: Primaries::BT2020,
            named_primaries: Some(NamedPrimaries::Bt2020),
            tf: TransferFunction::St2084Pq,
            luminances: TransferFunction::St2084Pq.default_luminances(),
            luminances_explicit: false,
            mastering: MasteringMetadata {
                max_luminance: Some(4000.0),
                min_luminance: Some(0.005),
                ..Default::default()
            },
            windows_encoding: WindowsEncoding::None,
        });
        let surface = SurfaceColorState {
            image_description: Some(movie_desc),
            render_intent: RenderIntent::Perceptual,
            representation: ColorRepresentation::default(),
            yuv_buffer: false,
        };

        let params = SurfaceShaderColorParams::compute(Some(&surface), &output);
        let flags = params.dst_params[3] as u32;
        assert_eq!(flags & 1, 1);
        assert_eq!(
            flags & 2,
            2,
            "4000-nit mastering on 1000-nit display must enable BT.2390"
        );
        assert_eq!(params.src_luminance[1], 4000.0);
        assert!(!output.surface_allows_direct_scanout(Some(&surface)));
    }

    #[test]
    fn passthrough_metadata_leaves_tone_mapping_to_the_display() {
        let mut output = OutputColorState::new_sdr(SdrEotf::Gamma22, 10);
        output.hdr_supported = true;
        output.hdr_active = true;
        output.target_primaries = Primaries::BT2020;
        output.max_luminance = 1000.0;
        output.min_luminance = 0.0;
        output.sdr_max_luminance = 100.0;

        let movie_desc = Arc::new(ImageDescription {
            id: ImageDescriptionId::next(),
            primaries: Primaries::BT2020,
            named_primaries: Some(NamedPrimaries::Bt2020),
            tf: TransferFunction::St2084Pq,
            luminances: TransferFunction::St2084Pq.default_luminances(),
            luminances_explicit: false,
            mastering: MasteringMetadata {
                max_luminance: Some(4000.0),
                min_luminance: Some(0.005),
                ..Default::default()
            },
            windows_encoding: WindowsEncoding::None,
        });

        let meta = output.metadata_from_surface(&movie_desc).unwrap();
        assert_eq!(meta.max_display_mastering_luminance, 4000);
        // MaxCLL must not claim the panel peak for 4000-nit content.
        assert_eq!(meta.max_cll, 4000);
        output.passthrough_hdr_metadata = Some(meta);
        assert_eq!(output.drm_hdr_metadata(), Some(meta));

        let surface = SurfaceColorState {
            image_description: Some(movie_desc),
            render_intent: RenderIntent::Perceptual,
            representation: ColorRepresentation::default(),
            yuv_buffer: false,
        };
        let params = SurfaceShaderColorParams::compute(Some(&surface), &output);
        let flags = params.dst_params[3] as u32;
        // The display tone-maps against passed-through metadata.
        assert_eq!(flags & 2, 0);
        assert!(output.surface_allows_direct_scanout(Some(&surface)));

        // Finalize must not clip below the declared peak.
        let fin = FinalizeShaderColorParams::from_output(&output, 0);
        assert_eq!(fin.dst_max_nits, 4000.0);

        // Without passthrough the compositor tone-maps to the panel as before.
        output.passthrough_hdr_metadata = None;
        let params = SurfaceShaderColorParams::compute(Some(&surface), &output);
        assert_eq!(params.dst_params[3] as u32 & 2, 2);
        let fin = FinalizeShaderColorParams::from_output(&output, 0);
        assert_eq!(fin.dst_max_nits, 1000.0);
    }

    #[test]
    fn hdr_surface_on_sdr_output_tonemaps_to_sdr() {
        let output = OutputColorState::new_sdr(SdrEotf::Gamma22, 8);
        let hdr_desc = Arc::new(ImageDescription::windows_bt2100());
        let surface = SurfaceColorState {
            image_description: Some(hdr_desc),
            render_intent: RenderIntent::Perceptual,
            representation: ColorRepresentation::default(),
            yuv_buffer: false,
        };

        let params = SurfaceShaderColorParams::compute(Some(&surface), &output);
        let flags = params.dst_params[3] as u32;
        assert_eq!(flags & 1, 1);
        assert_eq!(flags & 2, 2, "HDR on SDR output must tone-map");
        assert_eq!(
            flags & 4,
            4,
            "BT.2020 on sRGB output must enable soft gamut compression"
        );
        assert!(!output.surface_allows_direct_scanout(Some(&surface)));
    }

    #[test]
    fn sdr_color_to_linear_scene_handles_alpha_and_primaries() {
        let mut output = OutputColorState::new_sdr(SdrEotf::Gamma22, 10);
        output.hdr_active = true;
        output.target_primaries = Primaries::BT2020;
        output.sdr_max_luminance = 100.0;
        output.sdr_min_luminance = 0.0;

        let white = output.srgb_color_to_linear_scene(Color32F::new(1.0, 1.0, 1.0, 1.0));
        let [r, g, b, a] = white.components();
        assert!((r - 1.0).abs() < 1e-4 && (g - 1.0).abs() < 1e-4 && (b - 1.0).abs() < 1e-4);
        assert_eq!(a, 1.0);

        let black = output.srgb_color_to_linear_scene(Color32F::new(0.0, 0.0, 0.0, 1.0));
        assert_eq!(black.components(), [0.0, 0.0, 0.0, 1.0]);

        let half_white = output.srgb_color_to_linear_scene(Color32F::new(0.5, 0.5, 0.5, 0.5));
        let [hr, hg, hb, ha] = half_white.components();
        // Premultiplied (0.5, 0.5, 0.5, 0.5) represents unpremultiplied white at 50% alpha ->
        // linear optical premultiplied must be (0.5, 0.5, 0.5, 0.5)!
        assert!((hr - 0.5).abs() < 1e-4 && (hg - 0.5).abs() < 1e-4 && (hb - 0.5).abs() < 1e-4);
        assert_eq!(ha, 0.5);
    }

    #[test]
    fn srgb_tagged_sdr_surface_matches_gamma22_sdr_output_without_shadow_lift() {
        let output = OutputColorState {
            linear_compositing: true,
            ..OutputColorState::new_sdr(SdrEotf::Gamma22, 10)
        };
        let srgb_desc = Arc::new(ImageDescription::sdr_default(
            TransferFunction::CompoundPower24,
        ));
        let surface = SurfaceColorState {
            image_description: Some(srgb_desc),
            render_intent: RenderIntent::Perceptual,
            representation: ColorRepresentation::default(),
            yuv_buffer: false,
        };

        let params = SurfaceShaderColorParams::compute(Some(&surface), &output);
        assert_eq!(
            params.src_tf,
            TransferFunction::Gamma22.shader_id(),
            "sRGB-tagged SDR surface on Gamma22 SDR output should decode with Gamma22 to avoid +8/255 shadow lift"
        );
        assert!(output.surface_allows_direct_scanout(Some(&surface)));
    }

    #[test]
    fn scanout_agrees_with_composition_at_hdr_knee_and_for_sdr_adjustments() {
        let hdr = OutputColorState {
            hdr_active: true,
            max_luminance: 1000.0,
            target_primaries: Primaries::BT2020,
            ..OutputColorState::default()
        };
        let mut desc = ImageDescription::windows_bt2100();
        desc.mastering.max_cll = Some(1040.0);
        let surface = SurfaceColorState {
            image_description: Some(Arc::new(desc)),
            ..Default::default()
        };
        assert_ne!(
            SurfaceShaderColorParams::compute(Some(&surface), &hdr).dst_params[3] as u32 & 2,
            0
        );
        assert!(!hdr.surface_allows_direct_scanout(Some(&surface)));

        let mut sdr = OutputColorState::new_sdr(SdrEotf::Srgb, 8);
        let gamma22 = SurfaceColorState {
            image_description: Some(Arc::new(ImageDescription::sdr_default(
                TransferFunction::Gamma22,
            ))),
            ..Default::default()
        };
        assert!(!sdr.surface_allows_direct_scanout(Some(&gamma22)));
        assert!(sdr.surface_allows_direct_scanout(None));
        sdr.sdr_saturation = 0.5;
        assert!(!sdr.surface_allows_direct_scanout(None));
    }

    #[test]
    fn edid_parser_reads_local_hdr_edid_if_present() {
        let Ok(entries) = std::fs::read_dir("/sys/class/drm") else {
            return;
        };
        for entry in entries.flatten() {
            let name = entry.file_name();
            let name = name.to_string_lossy();
            if !name.contains('-') {
                continue;
            }
            let edid_path = entry.path().join("edid");
            let Ok(bytes) = std::fs::read(&edid_path) else {
                continue;
            };
            if bytes.is_empty() {
                continue;
            }
            let caps = EdidColorCaps::from_edid(&bytes);
            assert!(
                caps.is_some(),
                "libdisplay-info failed to parse non-empty EDID at {}",
                edid_path.display()
            );
            let caps = caps.unwrap();
            eprintln!("EDID {name}: {caps:?}");
        }
    }

    #[test]
    fn ycbcr_range_is_left_to_the_import_and_the_plane() {
        let rep = ColorRepresentation {
            coefficients: ColorCoefficients::Bt709,
            range: ColorRange::Limited,
            ..Default::default()
        };

        // RGB with limited range: the shader expands it, a plane cannot.
        assert!(rep.needs_shader(false));
        assert!(!rep.scanout_compatible(false));
        // YCbCr: EGL import and the plane's COLOR_RANGE expand it.
        assert!(!rep.needs_shader(true));
        assert!(rep.scanout_compatible(true));

        let output = OutputColorState::new_sdr(SdrEotf::Gamma22, 8);
        let yuv = SurfaceColorState {
            representation: rep,
            yuv_buffer: true,
            ..Default::default()
        };
        assert!(!yuv.needs_color_pipeline());
        assert!(output.surface_allows_direct_scanout(Some(&yuv)));
        assert_eq!(
            SurfaceShaderColorParams::compute(Some(&yuv), &output).limited_range,
            0
        );

        let rgb = SurfaceColorState {
            yuv_buffer: false,
            ..yuv.clone()
        };
        assert!(rgb.needs_color_pipeline());
        assert!(!output.surface_allows_direct_scanout(Some(&rgb)));
        assert_eq!(
            SurfaceShaderColorParams::compute(Some(&rgb), &output).limited_range,
            1
        );

        // Straight alpha needs the shader and cannot be blended by a plane, YCbCr or not.
        let straight = SurfaceColorState {
            representation: ColorRepresentation {
                alpha_mode: AlphaMode::Straight,
                ..rep
            },
            ..yuv
        };
        assert!(straight.needs_color_pipeline());
        assert!(!output.surface_allows_direct_scanout(Some(&straight)));
    }

    fn kms_hdr_output() -> OutputColorState {
        let mut output = OutputColorState::new_sdr(SdrEotf::Gamma22, 10);
        output.hdr_supported = true;
        output.hdr_active = true;
        output.target_primaries = Primaries::BT2020;
        output.max_luminance = 1000.0;
        output.min_luminance = 0.0;
        output.sdr_max_luminance = 203.0;
        output.kms_color_pipeline = true;
        output
    }

    fn apply_plane_transform(t: &PlaneColorTransform, rgb: [f64; 3]) -> [f64; 3] {
        let decode = |v: f64| match t.eotf {
            None => v,
            Some(PlaneEotf::Srgb) => srgb_eotf(v),
            Some(PlaneEotf::Power(p)) => v.clamp(0.0, 1.0).powf(f64::from(p)),
            Some(PlaneEotf::Pq125) => pq_eotf(v) / f64::from(SRGB_REFERENCE_WHITE_NITS),
            Some(PlaneEotf::Bt1886 { .. }) => unimplemented!(),
        };
        let lin = rgb.map(decode);
        let Some(m) = t.matrix else {
            return lin;
        };
        [0, 1, 2].map(|r| {
            m[r * 4] * lin[0] + m[r * 4 + 1] * lin[1] + m[r * 4 + 2] * lin[2] + m[r * 4 + 3]
        })
    }

    #[test]
    fn plane_transform_matches_composition_for_sdr() {
        let mut output = kms_hdr_output();
        output.sdr_min_luminance = 2.0;
        let t = output.plane_color_transform(None).unwrap();
        assert_eq!(t.eotf, Some(PlaneEotf::Power(2.2)));
        assert!(t.pre_matrix.is_none());

        for rgb in [
            [0.5f32, 0.2, 0.8],
            [1.0, 1.0, 1.0],
            [0.0, 0.0, 0.0],
            [0.1, 0.9, 0.4],
        ] {
            let expect =
                output.srgb_color_to_linear_scene(Color32F::new(rgb[0], rgb[1], rgb[2], 1.0));
            let got = apply_plane_transform(&t, rgb.map(f64::from));
            for (g, e) in got.iter().zip(expect.components()) {
                assert!(
                    (g - f64::from(e)).abs() < 1e-4,
                    "{rgb:?}: {got:?} vs {expect:?}"
                );
            }
        }
    }

    #[test]
    fn plane_transform_scales_pq_to_scene_white() {
        let output = kms_hdr_output();
        let desc = Arc::new(ImageDescription::windows_bt2100());
        let surface = SurfaceColorState {
            image_description: Some(desc),
            ..Default::default()
        };
        let t = output.plane_color_transform(Some(&surface)).unwrap();
        assert_eq!(t.eotf, Some(PlaneEotf::Pq125));
        // 203 cd/m² in PQ lands on 1.0 in the scene.
        let code = pq_oetf(203.0);
        let got = apply_plane_transform(&t, [code; 3]);
        for v in got {
            assert!((v - 1.0).abs() < 1e-3, "{got:?}");
        }
        assert!(output.surface_allows_direct_scanout(Some(&surface)));
    }

    #[test]
    fn plane_transform_converts_scrgb_linearly() {
        let output = kms_hdr_output();
        let surface = SurfaceColorState {
            image_description: Some(Arc::new(ImageDescription::windows_scrgb())),
            ..Default::default()
        };
        let t = output.plane_color_transform(Some(&surface)).unwrap();
        assert_eq!(t.eotf, None);
        assert!(!t.is_nonlinear());
        // scRGB 1.0 is 80 cd/m².
        let got = apply_plane_transform(&t, [1.0; 3]);
        for v in got {
            assert!((v - 80.0 / 203.0).abs() < 1e-4, "{got:?}");
        }
    }

    #[test]
    fn plane_transform_refuses_what_planes_cannot_do() {
        let mut output = kms_hdr_output();

        // Tone mapping.
        let bright = SurfaceColorState {
            image_description: Some(Arc::new(ImageDescription {
                mastering: MasteringMetadata {
                    max_luminance: Some(4000.0),
                    ..Default::default()
                },
                ..ImageDescription::windows_bt2100()
            })),
            ..Default::default()
        };
        assert!(output.plane_color_transform(Some(&bright)).is_none());
        assert!(!output.surface_allows_direct_scanout(Some(&bright)));

        // Straight alpha.
        let straight = SurfaceColorState {
            representation: ColorRepresentation {
                alpha_mode: AlphaMode::Straight,
                ..Default::default()
            },
            ..Default::default()
        };
        assert!(output.plane_color_transform(Some(&straight)).is_none());

        // Saturation adjustment of SDR content.
        output.sdr_saturation = 1.2;
        assert!(output.plane_color_transform(None).is_none());

        // Outside KMS color pipeline mode there is no plane transform.
        let mut shader = kms_hdr_output();
        shader.kms_color_pipeline = false;
        assert!(shader.plane_color_transform(None).is_none());
        assert!(!shader.surface_allows_direct_scanout(None));
    }

    #[test]
    fn plane_transform_folds_white_balance_and_crtc_follows() {
        let mut output = kms_hdr_output();
        output.gamma_white_balance = [1.0, 0.8, 0.6];
        let t = output.plane_color_transform(None).unwrap();
        let got = apply_plane_transform(&t, [1.0; 3]);
        assert!((got[0] - 1.0).abs() < 1e-4);
        assert!((got[1] - 0.8).abs() < 1e-4);
        assert!((got[2] - 0.6).abs() < 1e-4);

        let ctm = output.crtc_ctm().unwrap();
        assert_eq!(
            ctm,
            [
                1.0,
                0.0,
                0.0,
                0.0,
                0.8f32 as f64,
                0.0,
                0.0,
                0.0,
                0.6f32 as f64
            ]
        );
        assert!((output.crtc_pq_divisor() - 10000.0 / 203.0).abs() < 1e-9);

        output.gamma_white_balance = [1.0; 3];
        assert!(output.crtc_ctm().is_none());
    }

    #[test]
    fn plane_transform_expands_limited_range_rgb() {
        let output = kms_hdr_output();
        let surface = SurfaceColorState {
            representation: ColorRepresentation {
                range: ColorRange::Limited,
                ..Default::default()
            },
            ..Default::default()
        };
        let t = output.plane_color_transform(Some(&surface)).unwrap();
        let pre = t.pre_matrix.unwrap();
        let white = 235.0 / 255.0;
        assert!((pre[0] * white + pre[3] - 1.0).abs() < 1e-9);
        assert!((pre[0] * (16.0 / 255.0) + pre[3]).abs() < 1e-9);
    }

    #[test]
    fn cursor_color_transform_linear_kms_hdr() {
        let mut output = kms_hdr_output();
        output.sdr_max_luminance = 100.0;
        output.sdr_eotf = SdrEotf::Gamma22;

        // SDR output returns None.
        let sdr = OutputColorState::new_sdr(SdrEotf::Gamma22, 8);
        assert!(sdr.cursor_color_transform().is_none());

        let transform = output.cursor_color_transform().unwrap();
        assert!(matches!(transform, CursorColorTransform::Linear { .. }));

        // 4 ARGB8888 pixels: transparent, opaque white, 50% grey, 50%-alpha white (premul).
        let pixels: [u32; 4] = [0x0000_0000, 0xFFFF_FFFF, 0xFF80_8080, 0x8080_8080];
        let mut buf: Vec<u8> = pixels.iter().flat_map(|p| p.to_ne_bytes()).collect();
        transform.apply_argb8888(&mut buf, 4, 1, 16);

        let out: Vec<u32> = buf
            .chunks_exact(4)
            .map(|c| u32::from_ne_bytes([c[0], c[1], c[2], c[3]]))
            .collect();

        // Transparent pixel untouched.
        assert_eq!(out[0], 0x0000_0000);
        // Opaque white maps to 1.0 = scene_white_nits -> 255 in linear blend space.
        assert_eq!(out[1], 0xFFFF_FFFF);
        // 50% grey (~0.502)^2.2 = 0.2195 -> ~56 in linear space.
        let grey_r = (out[2] >> 16) & 0xff;
        assert!((54..=58).contains(&grey_r), "expected ~56, got {grey_r}");
        assert_eq!((out[2] >> 24) & 0xff, 0xff);
        // 50%-alpha white keeps premultiplied invariant c <= a and alpha intact.
        assert_eq!((out[3] >> 24) & 0xff, 0x80);
        assert_eq!((out[3] >> 16) & 0xff, 0x80);
    }

    #[test]
    fn cursor_color_transform_pq_gpu_hdr() {
        let mut output = kms_hdr_output();
        output.kms_color_pipeline = false;
        output.sdr_max_luminance = 100.0;
        output.gamma_white_balance = [1.0, 0.8, 0.5];

        let transform = output.cursor_color_transform().unwrap();
        assert!(matches!(transform, CursorColorTransform::Pq { .. }));

        // Opaque white at 100 nits with white balance [1.0, 0.8, 0.5].
        let mut buf = 0xFFFF_FFFFu32.to_ne_bytes();
        transform.apply_argb8888(&mut buf, 1, 1, 4);
        let px = u32::from_ne_bytes(buf);
        let a = (px >> 24) & 0xff;
        let r = (px >> 16) & 0xff;
        let g = (px >> 8) & 0xff;
        let b = px & 0xff;
        assert_eq!(a, 255);
        // PQ_OETF(100/10000) ≈ 0.5081 -> 130
        assert!((129..=131).contains(&r), "expected ~130, got {r}");
        // PQ_OETF(80/10000) ≈ 0.4859 -> 124
        assert!((123..=125).contains(&g), "expected ~124, got {g}");
        // PQ_OETF(50/10000) ≈ 0.4408 -> 112
        assert!((111..=113).contains(&b), "expected ~112, got {b}");
    }

    #[test]
    fn sdr_kms_regamma_lut_gamma22_and_srgb_accuracy() {
        // Exact NVIDIA logarithmic VSS segment layout from nvidia-drm-crtc.c.
        const SEG_SIZES_LOG2: [u32; 33] = [
            0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 2, 2, 3, 3, 3, 3, 3, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4,
            4, 5, 5, 5,
        ];
        let mut xs = vec![0.0f64];
        for (s, &log2n) in SEG_SIZES_LOG2.iter().enumerate() {
            let n = 1usize << log2n;
            let x0 = if s == 0 {
                0.0
            } else {
                2.0f64.powi(s as i32 - 33)
            };
            let x1 = 2.0f64.powi(s as i32 - 32);
            for j in 1..=n {
                xs.push(x0 + (x1 - x0) * j as f64 / n as f64);
            }
        }

        for (eotf_mode, eotf) in [
            (SdrEotf::Gamma22, gamma22_eotf as fn(f64) -> f64),
            (SdrEotf::Srgb, srgb_eotf as fn(f64) -> f64),
        ] {
            let mut output = OutputColorState::new_sdr(eotf_mode, 10);
            output.linear_compositing = true;
            output.kms_color_pipeline = true;

            let lut = output.sdr_crtc_regamma_lut(1024, None);
            assert_eq!(lut.len(), 1024);
            assert_eq!(lut[0], [0, 0, 0]);
            assert_eq!(lut[1023], [65535, 65535, 65535]);

            // Simulate nvidia-drm create_drm_olut_surface_vss + hardware VSS linear interpolation.
            let olut: Vec<f64> = xs
                .iter()
                .map(|&x_in| {
                    let u16_val = (pq_oetf(x_in * PQ_MAX_NITS) * 65535.0)
                        .round()
                        .clamp(0.0, 65535.0) as u16;
                    let idx = (u16_val >> 6) as usize;
                    let interp = u64::from(u16_val & 63);
                    let v = if interp > 0 && idx + 1 < 1024 {
                        let e0 = u64::from(lut[idx][0]);
                        let e1 = u64::from(lut[idx + 1][0]);
                        ((e0 * (63 - interp)) / 63 + (e1 * interp) / 63) as u16
                    } else {
                        lut[idx][0]
                    };
                    f64::from(v) / 65535.0
                })
                .collect();

            let eval_hw = |x: f64| -> f64 {
                let x = x / SDR_CRTC_PQ_DIVISOR;
                if x <= 0.0 {
                    return olut[0];
                }
                if x >= 1.0 {
                    return *olut.last().unwrap();
                }
                let idx = xs.partition_point(|&v| v <= x).saturating_sub(1);
                let hi = (idx + 1).min(xs.len() - 1);
                let t = (x - xs[idx]) / (xs[hi] - xs[idx]);
                olut[idx] * (1.0 - t) + olut[hi] * t
            };

            let mut max_err_10 = 0.0f64;
            for c in 0..=1023 {
                let target = c as f64 / 1023.0;
                let got = eval_hw(eotf(target));
                max_err_10 = max_err_10.max((got - target).abs() * 1023.0);
            }
            assert!(
                max_err_10 < 0.25,
                "{eotf_mode:?}: 10-bit max error too high: {max_err_10:.4}/1023"
            );
            // Dark OLED 8-bit codes must have negligible error (no shadow crush).
            for c in [0, 1, 2, 3, 5, 10, 20, 128, 255] {
                let target = c as f64 / 255.0;
                let got = eval_hw(eotf(target)) * 255.0;
                assert!(
                    (got - c as f64).abs() < 0.1,
                    "{eotf_mode:?}: code {c}/255 mapped to {got:.3}/255"
                );
            }
        }
    }

    #[test]
    fn sdr_kms_regamma_lut_composes_gamma_ramp() {
        let mut output = OutputColorState::new_sdr(SdrEotf::Gamma22, 10);
        output.linear_compositing = true;
        output.kms_color_pipeline = true;

        // Warm night-light ramp: R = 1.0, G = 0.75, B = 0.5 in electrical space.
        let size = 256usize;
        let mut ramp = Vec::with_capacity(size * 3);
        for scale in [1.0f64, 0.75, 0.5] {
            for i in 0..size {
                let v = (i as f64 / (size - 1) as f64 * scale * 65535.0).round() as u16;
                ramp.push(v);
            }
        }
        let lut = output.sdr_crtc_regamma_lut(1024, Some(&ramp));
        assert_eq!(lut[0], [0, 0, 0]);
        let [r, g, b] = lut[1023];
        assert_eq!(r, 65535);
        assert!((f64::from(g) / 65535.0 - 0.75).abs() < 1e-3);
        assert!((f64::from(b) / 65535.0 - 0.50).abs() < 1e-3);
    }

    #[test]
    fn sdr_kms_plane_and_cursor_transforms() {
        let mut output = OutputColorState::new_sdr(SdrEotf::Gamma22, 10);
        output.linear_compositing = true;
        output.kms_color_pipeline = true;
        output.sdr_min_luminance = 5.0; // HDR-only setting; must be ignored in SDR.
        output.gamma_white_balance = [1.0, 0.7, 0.4]; // Applied in CRTC OLUT, not plane matrix.

        // Untagged SDR scans out with pure 1D Gamma 2.2 EOTF and no 3x4 matrix.
        let t = output.plane_color_transform(None).unwrap();
        assert_eq!(t.eotf, Some(PlaneEotf::Power(2.2)));
        assert!(t.pre_matrix.is_none());
        assert!(t.matrix.is_none());
        assert!(output.surface_allows_direct_scanout(None));

        // Hardware cursor uses linear transform with zero black lift.
        let cursor = output.cursor_color_transform().unwrap();
        match cursor {
            CursorColorTransform::Linear {
                srgb_eotf,
                min_scale,
                ..
            } => {
                assert!(!srgb_eotf);
                assert_eq!(min_scale, 0.0);
            }
            _ => panic!("expected Linear cursor transform in SDR KMS mode"),
        }

        // Wide-gamut Display P3 SDR surface falls back to GPU for soft gamut compression.
        let p3_desc = Arc::new(ImageDescription {
            primaries: Primaries::DISPLAY_P3,
            named_primaries: Some(NamedPrimaries::DisplayP3),
            ..ImageDescription::sdr_default(TransferFunction::CompoundPower24)
        });
        let p3_surface = SurfaceColorState {
            image_description: Some(p3_desc),
            ..Default::default()
        };
        assert!(output.plane_color_transform(Some(&p3_surface)).is_none());

        // HDR surface on SDR output falls back to GPU for BT.2390 tone mapping.
        let hdr_surface = SurfaceColorState {
            image_description: Some(Arc::new(ImageDescription::windows_bt2100())),
            ..Default::default()
        };
        assert!(output.plane_color_transform(Some(&hdr_surface)).is_none());
    }

    #[test]
    fn capture_bpc_for_fourcc_and_finalize_dither_step() {
        assert_eq!(capture_bpc_for_fourcc(Fourcc::Abgr8888), 8);
        assert_eq!(capture_bpc_for_fourcc(Fourcc::Argb8888), 8);
        assert_eq!(capture_bpc_for_fourcc(Fourcc::Xrgb8888), 8);
        assert_eq!(capture_bpc_for_fourcc(Fourcc::Abgr2101010), 10);
        assert_eq!(capture_bpc_for_fourcc(Fourcc::Argb2101010), 10);
        assert_eq!(capture_bpc_for_fourcc(Fourcc::Xbgr2101010), 10);
        assert_eq!(capture_bpc_for_fourcc(Fourcc::Xrgb2101010), 10);
        assert_eq!(capture_bpc_for_fourcc(Fourcc::Abgr16161616f), 16);
        assert_eq!(capture_bpc_for_fourcc(Fourcc::Xbgr16161616f), 16);

        let base = OutputColorState::new_sdr(SdrEotf::Srgb, 8);

        let out8 = base.with_capture_fourcc(Fourcc::Xrgb8888);
        let fin8 = FinalizeShaderColorParams::from_output(&out8, 0);
        assert!((fin8.dither_step - 1.0 / 255.0).abs() < 1e-6);

        let out10 = base.with_capture_fourcc(Fourcc::Abgr2101010);
        let fin10 = FinalizeShaderColorParams::from_output(&out10, 0);
        assert!((fin10.dither_step - 1.0 / 1023.0).abs() < 1e-6);

        let out16 = base.with_capture_fourcc(Fourcc::Abgr16161616f);
        let fin16 = FinalizeShaderColorParams::from_output(&out16, 0);
        assert_eq!(fin16.dither_step, 0.0);
    }

    #[test]
    fn srgb_color_to_linear_scene_respects_eotf_min_luminance_and_saturation() {
        // 1. SdrEotf::Srgb vs SdrEotf::Gamma22 on dark tone 0.04.
        let g22 = OutputColorState::new_sdr(SdrEotf::Gamma22, 8);
        let srgb = OutputColorState::new_sdr(SdrEotf::Srgb, 8);
        let dark = Color32F::new(0.04, 0.04, 0.04, 1.0);
        let lin_g22 = g22.srgb_color_to_linear_scene(dark);
        let lin_srgb = srgb.srgb_color_to_linear_scene(dark);
        assert!((f64::from(lin_g22.r()) - gamma22_eotf(0.04)).abs() < 1e-5);
        assert!((f64::from(lin_srgb.r()) - srgb_eotf(0.04)).abs() < 1e-5);
        assert!(
            lin_srgb.r() > lin_g22.r() * 3.0,
            "sRGB linear toe should be noticeably brighter than Gamma 2.2 at 0.04"
        );
        assert_eq!(g22.ui_sdr_shader_params()[0], 0.0);
        assert_eq!(srgb.ui_sdr_shader_params()[0], 1.0);

        // 2. Oklab sdr_saturation: 0.0 desaturates to neutral gray; >1.0 boosts chroma;
        //    pure black & white remain invariant.
        let mut desat = OutputColorState::new_sdr(SdrEotf::Gamma22, 8);
        desat.sdr_saturation = 0.0;
        let red_ish = Color32F::new(0.8, 0.3, 0.2, 1.0);
        let lin_desat = desat.srgb_color_to_linear_scene(red_ish);
        assert!(
            (lin_desat.r() - lin_desat.g()).abs() < 5e-4
                && (lin_desat.g() - lin_desat.b()).abs() < 5e-4,
            "sdr_saturation=0.0 should desaturate to neutral gray, got {:?}",
            lin_desat.components()
        );
        assert_eq!(
            desat.srgb_color_to_linear_scene(Color32F::BLACK).components(),
            [0.0, 0.0, 0.0, 1.0]
        );
        let white_desat = desat.srgb_color_to_linear_scene(Color32F::new(1.0, 1.0, 1.0, 1.0));
        assert!((white_desat.r() - 1.0).abs() < 5e-4);

        let mut vivid = OutputColorState::new_sdr(SdrEotf::Gamma22, 8);
        vivid.sdr_saturation = 1.3;
        let lin_base = g22.srgb_color_to_linear_scene(red_ish);
        let lin_vivid = vivid.srgb_color_to_linear_scene(red_ish);
        assert!(
            (lin_vivid.r() - lin_vivid.b()) > (lin_base.r() - lin_base.b()) + 0.03,
            "sdr_saturation=1.3 should increase chroma spread: base={:?}, vivid={:?}",
            lin_base.components(),
            lin_vivid.components()
        );

        // 3. HDR sdr_min_luminance lifts black floor in HDR mode and is ignored in SDR mode.
        let mut hdr = OutputColorState::new_sdr(SdrEotf::Srgb, 10);
        hdr.hdr_active = true;
        hdr.target_primaries = Primaries::BT2020;
        hdr.max_luminance = 1000.0;
        hdr.sdr_max_luminance = 100.0;
        hdr.sdr_min_luminance = 2.0;
        let lifted_black = hdr.srgb_color_to_linear_scene(Color32F::BLACK);
        assert!((lifted_black.r() - 0.02).abs() < 1e-4);
        assert!((hdr.ui_sdr_shader_params()[1] - 0.02).abs() < 1e-5);
    }
}
